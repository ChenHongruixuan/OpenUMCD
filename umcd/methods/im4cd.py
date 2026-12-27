"""IM4CD: change detection as image matching (Chen et al., ISPRS JPRS 233, 2026).

A place that has not changed can be matched between the two images, even across sensors. A place that has changed cannot.

  1. modality-independent features (CFOG) of both images; feature points of both images
  2. match a template around every point in the other image; its offset says whether the structure is still there
  3. fit one transformation and drop the points with the largest residuals until the rest agrees: dropped points are changed
  4. from points to a map: a classifier trained on the superpixels that hold points, together with the matching response of every pixel and
     the share of changed points nearby, gives the probability of change of every superpixel
  5. conditional random field with local and nonlocal structural relationships, solved by one graph cut"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.graphcut import two_labels
from ..core.images import prepare, shrink
from ..core.matching import _project, cfog, feature_points, iterative_fit, match_dense, match_sparse, to_gray01
from ..core.segment import Objects, adjacency, slic, stack_pair
from ..core.threshold import otsu, otsu_top

INFO = dict(name='IM4CD', venue='ISPRS JPRS 2026', doi='10.1016/j.isprsjprs.2026.02.004', idea='template matching; robust to registration errors')


@dataclass
class Config:
    points: int = 0                    # feature points per image; 0: 1000 to 3000, depending on the size of the image
    template: int = 65                 # side of the template in working pixels, at most 1/6 of the image
    radius: int = 20                   # search radius in working pixels, larger than the registration error
    tau: float = 1.5                   # residual threshold in working pixels
    scale: int = 0                     # working scale (1: full resolution); 0: chosen automatically
    grow: tuple = (1.0, 1.5, 2.0)      # factors of the size of the template that are tried in turn
    pre: float = 0.0                   # standard deviation of the Gaussian filter before the gradients (working pixels)
    response: float = 0.6              # weight of the matching response of every pixel
    density: float = 0.3               # weight of the share of changed points nearby; the classifier has the remaining weight
    cut: str = 'top'                   # threshold of the probability of change: 'otsu' (two classes) or 'top' (upper one of three classes)
    alpha: float = 1.0                 # weight of the local relationships in the random field
    beta: float = 1.0                  # weight of the nonlocal relationships
    contrast: float = 1.0              # standard deviation to which the logits of the superpixels are scaled
    superpixels: int = 3000            # number of superpixels
    outline: str = 'both'              # image that the superpixels follow: 'both', 'first' or 'second'
    features: str = 'cfog+grey'        # of the superpixels: 'cfog', 'grey' (mean and spread), 'strength' (of the gradients) joined by '+'
    compactness: float = 0.3           # compactness of the superpixels
    background: float = 0.0            # weight of the superpixels without feature points as unchanged samples of the classifier; 1: as much as the others
    svm_c: float = 1.0                 # regularisation parameter C of the classifier
    k: int = 20                        # nonlocal neighbours
    eta: float = 1.0                   # how fast the pairwise weights fall with the disagreement between the two images
    agree: float = 0.5                 # share of points that must agree with one transformation to accept a scale
    probe: int = 500                   # points used to test a scale
    seed: int = 0                      # of the random numbers


# --------------------------------------------------------------------------------------------------------- matching
def label_points(p, offsets, q, cfg):
    """Points whose offset does not fit the common transformation are changed. p, offsets: in working pixels, q: working scale."""
    h, keep = iterative_fit(p, p + offsets, cfg.tau)
    return (~keep).astype(float), dict(scale=q, consistent=float(keep.mean()), H=h)


def match_points(gx, gy, cfg):
    """Feature points with the label changed (1) or unchanged (0), and the diagnostics of the matching.

    The working scale and the size of the template are tried from the finest to the coarsest on a random subset of the points. The first
    combination at which enough of them agree with one transformation is used for all points."""
    H, W = gx.shape
    points = cfg.points or int(np.clip(1350 * np.sqrt(H * W / 1e6), 1000, 3000))
    scales = [cfg.scale] if cfg.scale else [q for q in (1, 2, 4, 8) if q == 1 or min(H, W) // q >= 400]
    rng = np.random.default_rng(cfg.seed)
    best = None
    for q in scales:
        a, b = shrink(gx, q), shrink(gy, q)
        limit = int(min(a.shape) / 6)
        sizes = sorted({min(int(cfg.template * g), limit) // 2 * 2 + 1 for g in cfg.grow})
        pad = sizes[-1] // 2 + cfg.radius                                           # for templates at the border
        fx, fy = (np.pad(cfog(g, pre=cfg.pre), ((pad, pad), (pad, pad), (0, 0)), mode='reflect') for g in (a, b))
        p = np.unique(np.concatenate([feature_points(g, points, 2) for g in (a, b)]), axis=0)
        few = p if len(p) <= cfg.probe else p[np.sort(rng.choice(len(p), cfg.probe, replace=False))]
        for t in sizes:
            share = label_points(few, match_sparse(fx, fy, few + pad, t, cfg.radius), q, cfg)[1]['consistent']
            if best is None or share > best[0]:
                best = (share, q, t, p, fx, fy, pad)
            if share >= cfg.agree:
                break
        if share >= cfg.agree:
            break
    _, q, t, p, fx, fy, pad = best
    lab, info = label_points(p, match_sparse(fx, fy, p + pad, t, cfg.radius), q, cfg)
    full = np.minimum((p + 0.5) * q, [H - 1, W - 1]).astype(int)
    return full, lab, dict(info, template=t)


def dense_response(gx, gy, info, cfg):
    """Logarithm of the matching cost at the registered position for windows of three sizes, averaged."""
    a, b = shrink(gx, info['scale']), shrink(gy, info['scale'])
    c = np.array([[a.shape[0] / 2, a.shape[1] / 2]])
    t = np.round((_project(np.linalg.inv(info['H']), c) - c)[0]).astype(int)        # what the transformation does to the centre
    t = np.clip(t, -cfg.radius, cfg.radius)
    fx, fy = cfog(a, pre=cfg.pre), np.roll(cfog(b, pre=cfg.pre), (-t[0], -t[1]), (0, 1))
    z = [np.log(match_dense(fx, fy, w, 1).min(0) + 1e-3) for w in (17, 33, 65)]          # 3 x 3 offsets
    return sum((v - v.mean()) / v.std() for v in z) / 3


# ------------------------------------------------------------------------------------------------------- superpixels
def strength(g, sigma):
    """Strength of the gradients at one scale, averaged nearby; 1: the median of the image."""
    import cv2
    z = cv2.GaussianBlur(g, (0, 0), sigma)
    s = cv2.GaussianBlur(np.hypot(cv2.Sobel(z, cv2.CV_32F, 1, 0), cv2.Sobel(z, cv2.CV_32F, 0, 1)), (0, 0), 4)
    return s / max(float(np.median(s)), 1e-9)


def describe(x, y, cfg):
    """Superpixels of the pair, one feature vector per superpixel and image, and the pairwise terms. x, y: prepared images."""
    H, W = x.shape[:2]
    s = max(int(np.sqrt(H * W / 2e6)), 1)                          # segmentation on about two megapixels at most
    xs, ys = shrink(x, s), shrink(y, s)
    both, n = stack_pair(xs, ys, 1.0), xs.shape[2]
    seg = slic({'both': both, 'first': both[..., :n], 'second': both[..., n:]}[cfg.outline], cfg.superpixels, cfg.compactness)
    ob = Objects(seg)
    unit = lambda v: (v - v.mean(0)) / (v.std(0) + 1e-9) / np.sqrt(v.shape[1])
    parts = cfg.features.split('+')
    fs = []
    for img in (xs, ys):
        f = []
        if 'cfog' in parts:
            f.append(unit(ob.mean(cfog(to_gray01(img), pre=cfg.pre))))
        if 'grey' in parts:
            m = ob.mean(img)
            f += [unit(m), unit(np.sqrt(np.maximum(ob.mean(img ** 2) - m ** 2, 0)))]
        if 'strength' in parts:
            f += [unit(np.log(ob.mean(strength(to_gray01(img), q)[..., None]) + 0.05)) for q in (1.5, 3.0)]
        fs.append(np.concatenate(f, 1))
    return dict(step=s, seg=seg, objects=ob, fx=fs[0], fy=fs[1], terms=pairwise(*fs, adjacency(seg), ob.centres(), cfg), shape=(H, W))


def pairwise(xf, yf, edges, centres, cfg):
    """The local and the nonlocal pairwise terms for alpha = beta = 1: ends of the edges and their weights."""
    from sklearn.neighbors import NearestNeighbors
    n, (i, j) = len(xf), edges.T
    dx, dy = np.linalg.norm(xf[i] - xf[j], axis=1), np.linalg.norm(yf[i] - yf[j], axis=1)
    dist = np.linalg.norm(centres[i] - centres[j], axis=1)
    near = 2 / (2 * len(edges) / n) * np.exp(-cfg.eta * np.abs(dx / dx.mean() - dy / dy.mean())) * dist.mean() / np.maximum(dist, 1e-6)
    ends, far = [], []
    for own, other in ((xf, yf), (yf, xf)):
        nb = NearestNeighbors(n_neighbors=cfg.k + 1).fit(own).kneighbors(own, return_distance=False)[:, 1:]
        d = np.linalg.norm(other[:, None] - other[nb], axis=2)
        far.append((0.5 / cfg.k * np.exp(-cfg.eta * d / max(d.mean(), 1e-9))).ravel())
        ends.append(np.c_[np.repeat(np.arange(n), cfg.k), nb.ravel()])
    return (edges, near), (np.concatenate(ends), np.concatenate(far))


def expand(d, values):
    """Values of the superpixels as a map in the size of the images."""
    H, W = d['shape']
    i, j = np.minimum(np.arange(H) // d['step'], d['seg'].shape[0] - 1), np.minimum(np.arange(W) // d['step'], d['seg'].shape[1] - 1)
    return d['objects'].paint(values)[i][:, j]


# ---------------------------------------------------------------------------------------------- probability of change
def logit(p):
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


def classifier(feat, u, y, w, cfg):
    """Logits of all superpixels from an SVM that is trained on the superpixels u, with Platt's sigmoid."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.svm import SVC
    if cfg.background > 0:
        rest = np.setdiff1d(np.arange(len(feat)), u)
        u, y, w = np.r_[u, rest], np.r_[y, np.zeros(len(rest), bool)], np.r_[w, np.full(len(rest), cfg.background * w.sum() / max(len(rest), 1))]
    if min(y.sum(), (~y).sum()) < 10:                                                 # too few samples of one class
        return np.full(len(feat), float(logit(np.average(y, weights=w))))
    svm = lambda: SVC(C=cfg.svm_c, gamma='scale')
    held = np.empty(len(u))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=cfg.seed).split(u, y):
        held[b] = svm().fit(feat[u[a]], y[a], w[a]).decision_function(feat[u[b]])
    platt = LogisticRegression().fit(held[:, None], y, w)
    return platt.decision_function(svm().fit(feat[u], y, w).decision_function(feat)[:, None])


def nearby_changes(centres, pts, lab, sigma):
    """Logit of the share of changed points around each superpixel, with Gaussian weights."""
    from scipy.spatial.distance import cdist
    w = np.exp(-cdist(centres, pts, 'sqeuclidean') / (2 * sigma ** 2))
    return logit((w @ lab + lab.mean()) / (w.sum(1) + 1))


def change_probability(d, pts, lab, cfg, response=None, size=65):
    """response: matching cost of every pixel; size: side of the template in pixels of the images."""
    seg, ob, s = d['seg'], d['objects'], d['step']
    idx = seg[np.minimum(pts[:, 0] // s, seg.shape[0] - 1), np.minimum(pts[:, 1] // s, seg.shape[1] - 1)]
    u, inv = np.unique(idx, return_inverse=True)
    share = np.bincount(inv, weights=lab) / np.bincount(inv)
    z = (1 - cfg.response - cfg.density) * classifier(np.concatenate([d['fx'], d['fy']], 1), u, share > 0.5, np.abs(2 * share - 1) + 1e-3, cfg)
    if cfg.response > 0:
        import cv2
        from sklearn.linear_model import LogisticRegression
        v = ob.mean(cv2.resize(response.astype(np.float32), seg.shape[::-1], interpolation=cv2.INTER_LINEAR))[:, 0]
        q = (v - v.mean()) / v.std()
        if 0 < (lab > 0.5).sum() < len(lab):
            m = LogisticRegression().fit(q[idx][:, None], lab > 0.5)
            q = m.intercept_[0] + max(m.coef_[0, 0], 0.1) * q
        z = z + cfg.response * q
    if cfg.density > 0:
        z = z + cfg.density * nearby_changes((ob.centres() + 0.5) * s, pts, lab, size / 4)
    z = z - {'otsu': otsu, 'top': otsu_top}[cfg.cut](z, weights=ob.size)
    spread = float(np.sqrt(np.average((z - np.average(z, weights=ob.size)) ** 2, weights=ob.size)))
    if spread > 1e-6:
        z = z * cfg.contrast / spread
    return 1 / (1 + np.exp(-z))


def random_field(prob, terms, cfg):
    """The labels of the superpixels that minimise unary + alpha * local + beta * nonlocal energy."""
    p = np.clip(prob, 1e-3, 1 - 1e-3)
    used = [(e, c * w) for (e, c), w in zip(terms, (cfg.alpha, cfg.beta)) if w > 0]
    if not used:
        return p > 0.5
    return two_labels(-np.log(1 - p), -np.log(p), *(np.concatenate(v) for v in zip(*used)))


def run(pair, cfg: Config = Config()) -> dict:
    x, y = prepare(pair.t1, pair.type_t1), prepare(pair.t2, pair.type_t2)
    gx, gy = to_gray01(x), to_gray01(y)
    pts, lab, info = match_points(gx, gy, cfg)
    response = dense_response(gx, gy, info, cfg) if cfg.response > 0 else None
    d = describe(x, y, cfg)
    prob = change_probability(d, pts, lab, cfg, response, info['template'] * info['scale'])
    return dict(change_map=expand(d, random_field(prob, d['terms'], cfg)), difference=expand(d, prob), points=pts, changed_points=lab > 0.5, matching=info)
