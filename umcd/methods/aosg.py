"""AOSG: adaptive optimization of structured graphs (Han et al., International Journal of Applied Earth Observation and Geoinformation 126, 2024).

The patches that look most like a patch in one image should also look like it in the other image. The number of similar patches is chosen for every
patch, and they are searched among the unchanged patches only, which are found again in every round. A pixel has changed if most pixels of the 5 x 5
pixels around it are above the threshold.

Written with reference to the paper and the MATLAB code by Te Han (https://github.com/rshante0426/AOSG)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit, prange

from ..core.images import enlarge, reduction, shrink
from ..core.superpixels import inputs, without_outliers
from ..core.threshold import otsu
from ..parallel import THREADS

INFO = dict(name='AOSG', venue='JAG 2024', doi='10.1016/j.jag.2023.103630', idea='similar patches, chosen adaptively among the unchanged ones',
            code='https://github.com/rshante0426/AOSG')


@dataclass
class Config:
    patches: int = 10000               # N_s: approximate number of patches; their size follows from it
    share: float = 0.03                # largest number of similar patches, relative to the number of unchanged patches
    clusters: int = 3                  # clusters of the distances; the similar patches are those in the nearest cluster
    rounds: int = 6                    # rounds with a new set of unchanged patches
    fusion: str = 'bayes'              # fusion of the change levels of the two images: 'bayes'; 'first' or 'second': those of one image only
    log: bool = True                   # logarithm of SAR images
    bands: tuple | None = None         # ((bands of the first image), (bands of the second one)); None: all
    clip: float = 0.0                  # percent of the pixels of every band that are cut at both ends
    working: float = 6e5               # number of pixels at which the method works; larger images are reduced


def unit(z):
    return (z - z.min()) / max(z.max() - z.min(), 1e-12)


def features(x, p, rows, cols):
    """Mean, variance and sum of the gradient magnitudes of the patches with the centres rows x cols, all in the range of the mean: (N, 3)."""
    import cv2
    k = 2 * p + 1
    x = x.astype(np.float64)
    mean = cv2.boxFilter(x.mean(2), -1, (k, k))
    var = cv2.boxFilter((x ** 2).mean(2), -1, (k, k)) - mean ** 2
    grey = x @ np.array([0.299, 0.587, 0.114]) if x.shape[2] == 3 else x.mean(2)
    z = np.lib.stride_tricks.sliding_window_view(grey, (k, k))[np.ix_(rows - p, cols - p)]
    z = np.pad(z, ((0, 0), (0, 0), (1, 1), (1, 1)))                            # the pixels around a patch count as zero
    dx = z[..., 2:] - z[..., :-2]
    dy = z[..., 2:, :] - z[..., :-2, :]
    dx, dy = (dx[..., :-2, :] + dx[..., 1:-1, :] + dx[..., 2:, :]) / 3, (dy[..., :-2] + dy[..., 1:-1] + dy[..., 2:]) / 3
    f = [mean[np.ix_(rows, cols)].ravel(), var[np.ix_(rows, cols)].ravel(), np.hypot(dx, dy).sum((2, 3)).ravel()]
    return np.stack([f[0], *(f[0].min() + (f[0].max() - f[0].min()) * unit(q) for q in f[1:])], 1)


@njit(cache=True)
def _first_cluster(v, clusters):
    """Size of the first cluster of the sorted values v (k-means in one dimension)."""
    end, c = np.zeros(clusters + 1, np.int64), np.linspace(v[0], v[-1], clusters)
    end[-1] = len(v)
    for _ in range(100):
        new = np.searchsorted(v, (c[1:] + c[:-1]) / 2, side='right')
        if (new == end[1:-1]).all():
            break
        end[1:-1] = new
        for q in range(clusters):
            if end[q + 1] > end[q]:
                c[q] = v[end[q]:end[q + 1]].mean()
    return max(end[1], 1)


@njit(parallel=True, cache=True)
def _nearest_cluster(d, clusters):
    """Size of the first cluster of every row of d, which is sorted."""
    out = np.empty(len(d), np.int64)
    for i in prange(len(d)):
        out[i] = _first_cluster(d[i], clusters)
    return out


@njit(parallel=True, cache=True)
def _mean_of_first(f, idx, k):
    """Mean of the rows idx[i, :k[i]] of f, for every i."""
    out = np.zeros((len(idx), f.shape[1]))
    for i in prange(len(idx)):
        for q in range(k[i]):
            for c in range(f.shape[1]):
                out[i, c] += f[idx[i, q], c]
        for c in range(f.shape[1]):
            out[i, c] /= k[i]
    return out


def levels(fx, fy, cfg):
    """Change levels of the patches in both images."""
    from scipy.spatial import cKDTree
    use = np.arange(len(fx))
    square = lambda a, b: ((a - b) ** 2).sum(1)
    for _ in range(cfg.rounds):
        most = min(max(int(round(cfg.share * len(use))), cfg.clusters + 1), len(use))
        trees, out = [cKDTree(f[use]) for f in (fx, fy)], []
        for part in np.array_split(np.arange(len(fx)), len(fx) * most // 5_000_000 + 1):                        # in parts, to save memory
            near = [t.query(f[part], most, workers=THREADS) for t, f in zip(trees, (fx, fy))]
            row = []
            for f, (d, own), (_, other) in ((fx, *near), (fy, *near[::-1])):
                k = _nearest_cluster(d, cfg.clusters)
                a, b = _mean_of_first(f[use], own, k), _mean_of_first(f[use], other, k)
                row.append(np.abs(square(b, f[part]) + square(b, a) - square(a, f[part])))
            out.append(row)
        out = [without_outliers(np.concatenate(v)) for v in zip(*out)]
        use = np.flatnonzero(out[0] <= otsu(out[0]))
    return out


def paint(f, rows, cols, p, shape):
    """Mean over the patches that cover a pixel."""
    out = f.reshape(len(rows), len(cols))
    for axis, (c, n) in enumerate(((rows, shape[0]), (cols, shape[1]))):
        cover = (np.abs(np.arange(n)[:, None] - c[None]) <= p).astype(np.float64)
        cover /= np.maximum(cover.sum(1, keepdims=True), 1)
        out = np.moveaxis(np.tensordot(cover, out, (1, axis)), 0, axis)
    return out


def bayes(u, v, rounds=15):
    """Fusion of two maps (Zhao et al., Signal Processing 177, 2020): v + z, where z is smooth, mostly zero and close to u - v for most pixels."""
    y, h = u - v, np.zeros(u.shape)
    a, b, rho, ta, tb = np.ones(u.shape), np.ones(u.shape), 1.0, 1.0, 1.0
    g = [np.zeros(u.shape)] * 2
    freq = np.fft.fftfreq(u.shape[0])[:, None], np.fft.rfftfreq(u.shape[1])[None]
    diff = [np.exp(2j * np.pi * f) - 1 for f in freq]                          # differences between neighbours, in the frequency domain
    norm = 1 + sum(np.abs(d) ** 2 for d in diff)
    for _ in range(rounds):
        for _ in range(2):
            z = (2 * a * y + rho * h) / (2 * a + 2 * b + rho)
            h = np.fft.irfft2((np.fft.rfft2(z) + sum(np.conj(d) * np.fft.rfft2(q) for d, q in zip(diff, g))) / norm, u.shape)
            g = [np.diff(h, axis=k, append=np.take(h, [-1], k)) for k in (0, 1)]
            g = [np.sign(q) * np.maximum(np.abs(q) - 0.5 / rho, 0) for q in g]
        b = np.sqrt(2 / tb / (z ** 2 + 1e-6))
        a = np.sqrt(2 / ta / (y - z + 1e-6) ** 2)
        b = np.minimum(b, 2 * a)
        rho = (a + b) / 2
        tb, ta = np.mean(1 / (b + 1e-6) + tb / 2), np.mean(1 / (a + 1e-6) + ta / 2)
    return v + z


def run(pair, cfg: Config = Config()) -> dict:
    import cv2
    s = reduction(pair.shape, cfg.working)
    x, y = (shrink(z, s) for z in inputs(pair, cfg))
    H, W = x.shape[:2]
    p = max(int(np.sqrt(H * W / cfg.patches)), 1)
    rows, cols = (np.unique(np.append(np.arange(p, n - p, p), n - p - 1)) for n in (H, W))
    f = levels(*(features(z, p, rows, cols) for z in (x, y)), cfg)
    u, v = (unit(paint(z, rows, cols, p, (H, W))) for z in f)
    di = without_outliers(bayes(u, v)) if cfg.fusion == 'bayes' else {'first': u, 'second': v}[cfg.fusion]
    cm = cv2.medianBlur((di > otsu(di)).astype(np.uint8), 5)
    return dict(change_map=enlarge(cm, pair.shape, nearest=True) > 0, difference=enlarge(di, pair.shape))
