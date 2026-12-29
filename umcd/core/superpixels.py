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


def blur(img, side):
    """Mean filter."""
    import cv2
    return cv2.blur(img, (side, side), borderType=cv2.BORDER_REFLECT).reshape(img.shape)


def quantiles(o: Objects, img, shares):
    """Quantiles of every band in every superpixel: (shares, bands, N). img: values >= 0."""
    at = np.clip(np.asarray(shares)[:, None] * o.size - 0.5, 0, o.size - 1)    # place among the sorted values, with linear interpolation
    lo = np.floor(at).astype(np.int64)
    hi, t = np.minimum(lo + 1, o.size - 1), at - lo
    out = np.empty((len(at), img.shape[2], o.n))
    number = o.lab.ravel().astype(np.uint64) << np.uint64(32)
    for b in range(img.shape[2]):                                              # sorts one integer per pixel: first the superpixel, then the value
        bits = np.abs(img[..., b]).astype(np.float32).ravel().view(np.uint32)
        s = np.sort(number | bits).astype(np.uint32).view(np.float32).astype(np.float64)
        out[:, b] = (1 - t) * s[o.ptr[:-1] + lo] + t * s[o.ptr[:-1] + hi]
    return out


def unit(f):
    """Every feature divided by its maximum. f: (..., N)."""
    return f / (f.max(-1, keepdims=True) + 1e-12)


def statistics(o: Objects, img):
    """Mean, variance and median of every band in every superpixel, each divided by its maximum: (3, bands, N)."""
    x = img.astype(np.float64)
    m = o.mean(x)
    v = np.maximum(o.mean(x ** 2) - m ** 2, 0) * (o.size / np.maximum(o.size - 1, 1))[:, None]
    return unit(np.stack([m.T, v.T, quantiles(o, img, (0.5,))[0]]))


def quartiles(o: Objects, img):
    """Mean and the three quartiles of every band in every superpixel: (4, bands, N)."""
    return np.concatenate([o.mean(img.astype(np.float64)).T[None], quantiles(o, img, (0.25, 0.5, 0.75))])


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
    """Weights of the k_i nearest neighbours of every node i that sum to one and fall linearly to zero at neighbour k_i + 1; equal weights if all
    of them have the same distance. Sparse (N, N)."""
    from scipy.sparse import csr_matrix
    n, m = len(d), int(k.max()) + 1
    i, v = smallest(d, m)
    use = np.arange(m)[None] < k[:, None]
    last = np.take_along_axis(v, k[:, None], 1)
    w = np.where(use, (last - v) / (k[:, None] * last - np.where(use, v, 0).sum(1, keepdims=True) + 1e-12), 0)
    w = np.where(w.any(1, keepdims=True), w, use / k[:, None])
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


def solve(shift, scale, lap, b, x, square=None, tol=1e-5, steps=200):
    """X with X (shift I + scale L) = B by conjugate gradients with diagonal scaling, all rows at once; x: first guess.

    square: a sparse matrix M; M M^T is added to the matrix in brackets."""
    def a(z):
        q = shift * z + scale * (lap @ z.T).T
        return q if square is None else q + (square @ (square.T @ z.T)).T
    m = 1 / (shift + scale * lap.diagonal() + (0 if square is None else np.asarray(square.multiply(square).sum(1)).ravel()))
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


def edge_distances(fx, fy, edges):
    """Squared distance between the two superpixels of every edge in both images."""
    return [((f[:, edges[:, 0]] - f[:, edges[:, 1]]) ** 2).sum(0) for f in (fx, fy)]


def edge_similarity(fx, fy, edges, dist):
    """Weights of the edges: high where both images, or neither of them, show a border between two superpixels."""
    a, b = (np.exp(-d / (2 * d.mean())) for d in edge_distances(fx, fy, edges))
    t = np.exp(-0.5)
    w = np.where((a > t) & (b > t), a * b, np.where(a > t, (1 - a) * b, np.where(b > t, a * (1 - b), (a * b + (1 - a) * (1 - b)) / 2)))
    return w / dist


def edge_agreement(fx, fy, edges, dist):
    """The same with one exponential function: high where both images show no border, low where only one of them does."""
    a, b = (d / (2 * d.mean()) for d in edge_distances(fx, fy, edges))
    return np.exp(-np.where(a > 0.5, np.where(b > 0.5, 1, 1 + a - b), np.where(b > 0.5, 1 + b - a, a + b))) / dist


def edge_sigmoid(dx, dy, rx, ry):
    """Agreement of the two images on an edge, from 0 to 1: more than 1/2 if both distances are below their references rx and ry, less if only one is."""
    return 1 / (1 + np.exp(-np.where((dx > rx) & (dy > ry), 0, 2 * (dx / rx - 1) * (dy / ry - 1))))


def segment_vectors(o: Objects, delta, balance) -> dict:
    """Change map and change level from one change vector per superpixel, delta: (D, N)."""
    level = (delta ** 2).sum(0)
    edges, dist = neighbours(o)
    d = ((delta[:, edges[:, 0]] - delta[:, edges[:, 1]]) ** 2).sum(0)
    similarity = np.exp(-d / max(2 * d.mean(), 1e-300)) / dist
    changed = segmentation([without_outliers(level)], similarity, edges, balance, np.log(2))
    return dict(change_map=o.paint(changed), difference=o.paint(level))
