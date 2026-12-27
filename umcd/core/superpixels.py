"""Steps that the graph methods share: normalisation, features and graphs of superpixels, image regression and the Markov segmentation.

Python versions of the MATLAB code by Yuli Sun (https://github.com/yulisun), licences MIT and Apache-2.0, see THIRD_PARTY.md."""
from __future__ import annotations

import numpy as np

from .graphcut import two_labels
from .images import logarithm
from .segment import Objects, adjacency
from .threshold import otsu


def rescale(img, kind, clip=0.0):
    """Logarithm for SAR, then the range of the whole image, all bands together, becomes [0, 1].

    clip > 0: every band is scaled on its own, and clip percent of its pixels are cut at both ends."""
    x = logarithm(img, kind).astype(np.float64)
    lo, hi = np.percentile(x, [clip, 100 - clip], axis=(0, 1)) if clip > 0 else (x.min(), x.max())
    return np.clip((x - lo) / np.maximum(hi - lo, 1e-12), 0, 1).astype(np.float32)


def inputs(pair, cfg):
    """The two images, rescaled. Fields of cfg: bands, log, clip."""
    a, b = cfg.bands or (slice(None),) * 2
    kinds = (pair.type_t1, pair.type_t2) if cfg.log else ('opt', 'opt')
    return rescale(pair.t1[..., a], kinds[0], cfg.clip), rescale(pair.t2[..., b], kinds[1], cfg.clip)


def statistics(o: Objects, img):
    """Mean, variance and median of every band in every superpixel, each divided by its maximum: (3, bands, N)."""
    x = img.reshape(-1, img.shape[2]).astype(np.float64)
    m = o.mean(x.reshape(*img.shape))
    v = np.maximum(o.mean((x ** 2).reshape(*img.shape)) - m ** 2, 0) * (o.size / np.maximum(o.size - 1, 1))[:, None]
    med = np.empty_like(m)
    lab = o.lab.ravel()
    lo, hi = o.ptr[:-1] + (o.size - 1) // 2, o.ptr[:-1] + o.size // 2
    for b in range(x.shape[1]):
        s = x[np.lexsort((x[:, b], lab)), b]
        med[:, b] = (s[lo] + s[hi]) / 2
    f = np.stack([m, v, med]).transpose(0, 2, 1)
    return f / (f.max(2, keepdims=True) + 1e-12)


def sqdist(a, b):
    """Squared distances between the columns of a (D, N) and of b (D, M)."""
    a, b = a.astype(np.float64), b.astype(np.float64)
    na, nb = (a * a).sum(0), (b * b).sum(0)
    out = np.empty((len(na), len(nb)), np.float32)
    for i in range(0, len(na), 512):                                           # in blocks
        out[i:i + 512] = np.maximum(na[i:i + 512, None] + nb - 2 * a[:, i:i + 512].T @ b, 0)
    return out


def smallest(d, k, columns=None):
    """Indices and values of the k smallest entries of every row, in ascending order. columns: the entries that are searched; None: all."""
    i, v = np.empty((len(d), k), np.int64), np.empty((len(d), k), d.dtype)
    for a in range(0, len(d), 512):                                            # in blocks
        q = d[a:a + 512] if columns is None else d[a:a + 512][:, columns]
        p = np.argpartition(q, k - 1, 1)[:, :k]
        w = np.take_along_axis(q, p, 1)
        o = np.argsort(w, 1, kind='stable')
        i[a:a + 512], v[a:a + 512] = np.take_along_axis(p, o, 1), np.take_along_axis(w, o, 1)
    return (i if columns is None else columns[i]), v


def without_outliers(x):
    out = x - x.mean() > 3 * x.std(ddof=1)
    return np.where(out, x[~out].max(), x)


# --------------------------------------------------------------------------------------------------------- graphs and regression
def probabilistic(d, k):
    """Weights of the k_i nearest neighbours of every node i that sum to one and fall linearly to zero at neighbour k_i + 1. Sparse (N, N)."""
    from scipy.sparse import csr_matrix
    n, m = len(d), int(k.max()) + 1
    i, v = smallest(d, m)
    use = np.arange(m)[None] < k[:, None]
    last = np.take_along_axis(v, k[:, None], 1)
    w = np.where(use, (last - v) / (k[:, None] * last - np.where(use, v, 0).sum(1, keepdims=True) + 1e-12), 0)
    return csr_matrix((w.ravel(), i.ravel(), np.arange(0, n * m + 1, m)), (n, n))


def adaptive_graph(d):
    """Probabilistic graph in which a node has as many neighbours as it is a neighbour of others, at most sqrt(N). d: distances (N, N)."""
    n = len(d)
    k = int(round(np.sqrt(n))) + 1
    return probabilistic(d, np.clip(np.bincount(smallest(d, k)[0].ravel(), minlength=n), int(round(k / 10)) + 1, k) - 1)


def laplacian(s):
    from scipy.sparse import diags
    a = (s + s.T) / 2
    return diags(np.asarray(a.sum(1)).ravel()) - a


def solve(shift, scale, lap, b, x, tol=1e-5, steps=200):
    """X with X (shift I + scale L) = B by conjugate gradients with diagonal scaling, all rows at once; x: first guess."""
    a = lambda z: shift * z + scale * (lap @ z.T).T
    m = 1 / (shift + scale * lap.diagonal())
    r = b - a(x)
    z = r * m
    p, rz = z, (r * z).sum(1, keepdims=True)
    limit = tol ** 2 * (b * b).sum(1)
    for _ in range(steps):
        if ((r * r).sum(1) <= limit).all():
            break
        q = a(p)
        t = rz / np.maximum((p * q).sum(1, keepdims=True), 1e-300)
        x, r = x + t * p, r - t * q
        z = r * m
        new = (r * z).sum(1, keepdims=True)
        p, rz = z + new / np.maximum(rz, 1e-300) * p, new
    return x


def shrink_columns(q, a):
    """Makes every column of q shorter by a; columns shorter than a become zero."""
    return q * np.maximum(1 - a / np.maximum(np.sqrt((q ** 2).sum(0)), 1e-300), 0)


# ---------------------------------------------------------------------------------------------------------- Markov segmentation
def neighbours(o: Objects):
    """Superpixels that touch or whose centres are closer than two superpixel diameters, and the distance of their centres."""
    from scipy.spatial import cKDTree
    c = np.round(o.centres())
    r = 2 * round(np.sqrt(o.lab.size / o.n))
    near = cKDTree(c).query_pairs(r - 1e-9, output_type='ndarray')
    e = np.unique(np.sort(np.concatenate([adjacency(o.lab), near.astype(np.int64)]), 1), axis=0)
    return e, np.maximum(np.linalg.norm(c[e[:, 0]] - c[e[:, 1]], axis=1), 1)


def segmentation(levels, similarity, edges, balance, extra=0.0):
    """Markov segmentation. levels: change levels (one or two arrays); similarity: weight of every edge; balance: weight of the data
    against the neighbourhood, the smaller the smoother the map."""
    n = len(levels[0])
    top = np.bincount(edges.ravel(), np.repeat(similarity, 2), n).max() + extra
    unchanged, changed, sure = 0, 0, True
    for f in levels:
        z = f / max(f.max(), 1e-12)
        t = 2 * max(otsu(z, 256), 1e-6)
        with np.errstate(divide='ignore'):
            changed = changed - balance * np.log(np.maximum(z / t, 1e-12))
            unchanged = unchanged - balance * np.log(np.maximum(np.abs(1 - z / t), 1e-12))
        sure = sure & (z > t)
    changed, unchanged = np.where(sure, 0, changed), np.where(sure, top, unchanged)
    return two_labels(unchanged, changed, edges, 2 * (1 - balance) * similarity)


def edge_similarity(fx, fy, edges, dist):
    """Weights of the edges: high where both images, or neither of them, show a border between two superpixels."""
    v = []
    for f in (fx, fy):
        d = ((f[:, edges[:, 0]] - f[:, edges[:, 1]]) ** 2).sum(0)
        v.append(np.exp(-d / (2 * d.mean())))
    a, b, t = v[0], v[1], np.exp(-0.5)
    w = np.where((a > t) & (b > t), a * b, np.where(a > t, (1 - a) * b, np.where(b > t, a * (1 - b), (a * b + (1 - a) * (1 - b)) / 2)))
    return w / dist


def segment_vectors(o: Objects, delta, balance) -> dict:
    """Change map and change level from one change vector per superpixel, delta: (D, N)."""
    level = (delta ** 2).sum(0)
    edges, dist = neighbours(o)
    d = ((delta[:, edges[:, 0]] - delta[:, edges[:, 1]]) ** 2).sum(0)
    similarity = np.exp(-d / max(2 * d.mean(), 1e-300)) / dist
    changed = segmentation([without_outliers(level)], similarity, edges, balance, np.log(2))
    return dict(change_map=o.paint(changed), difference=o.paint(level))
