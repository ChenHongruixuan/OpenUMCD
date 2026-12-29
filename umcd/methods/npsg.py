"""NPSG: nonlocal patch similarity based graph (Sun et al., Pattern Recognition 109, 2021).

The patches that look most like a patch in one image should also look like it in the other one. The change level of a patch is the
difference between its mean distance to these patches and to its own most similar ones. PCA and k-means divide the levels into two clusters.

Python version of the MATLAB code by Yuli Sun, Copyright (c) 2020 (https://github.com/yulisun/NPSG), MIT licence, see THIRD_PARTY.md."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit, prange

from ..core.images import enlarge, reduction, shrink
from ..core.superpixels import inputs, without_outliers
from ..core.threshold import finish, pca_kmeans

INFO = dict(name='NPSG', venue='Pattern Recognition 2021', doi='10.1016/j.patcog.2020.107598', idea='similarity graph between image patches',
            code='https://github.com/yulisun/NPSG')


@dataclass
class Config:
    patch: int = 2                     # p_s: a patch has (2 p_s + 1)^2 pixels
    search: int = 50                   # w_s: half width of the search window
    step_search: int = 5               # delta_s: distance between the candidates
    step: int = 3                      # delta_p: distance between the patches
    k: int = 35                        # similar patches
    log: bool = True                   # logarithm of SAR images
    bands: tuple | None = None         # ((bands of the first image), (bands of the second one)); None: all
    clip: float = 0.0                  # percent of the pixels of every band that are cut at both ends
    outliers: bool = False             # True: values above mean + 3 standard deviations are cut
    working: float = 6e5               # number of pixels at which the method works; larger images are reduced
    block: int = 5                     # 3, 5 or 7: PCA and k-means with blocks of this size, see core/threshold.py; 0: Otsu threshold


@njit(fastmath=True, cache=True)
def _distance(x, width, bands, i, j, r, c, n):
    """Squared distance between the n x n patches with the corners (i, j) and (r, c), divided by the number of bands. x: the image as a vector."""
    s = 0.0
    for e in range(n):
        a, b = np.uintp(((i + e) * width + j) * bands), np.uintp(((r + e) * width + c) * bands)
        for q in range(np.uintp(n * bands)):                                   # one row of both patches, all bands
            g = x[a + q] - x[b + q]
            s += g * g
    return s / bands


@njit(cache=True)
def _keep(best, where, n, d, i):
    """Keep the len(best) smallest values seen so far, sorted. n: how many there are; d, i: a new value and its index. Returns the new n."""
    if n == len(best) and d >= best[-1]:
        return n
    n = min(n + 1, len(best))
    q = n - 1
    while q > 0 and best[q - 1] > d:
        best[q], where[q] = best[q - 1], where[q - 1]
        q -= 1
    best[q], where[q] = d, i
    return n


@njit(parallel=True, fastmath=True, cache=True)
def _levels(x, y, p, w, ds, dp, k):
    H, W = x.shape[:2]
    xs, ys = x.ravel(), y.ravel()
    rows, cols = (H + dp - 1) // dp, (W + dp - 1) // dp
    out = np.zeros((2, rows, cols))
    reach = (w - p) // ds
    for a in prange(rows):
        dx, dy = np.empty((2 * reach + 1) ** 2, np.float64), np.empty((2 * reach + 1) ** 2, np.float64)
        vx, vy, ox, oy = np.empty(k, np.float64), np.empty(k, np.float64), np.empty(k, np.int64), np.empty(k, np.int64)
        for b in range(cols):
            i, j = a * dp, b * dp
            i0, j0 = min(max(i, p), H - 1 - p), min(max(j, p), W - 1 - p)
            n, m = 0, 0
            for u in range(-reach, reach + 1):
                r = i + u * ds
                if r - p < 0 or r + p >= H:
                    continue
                for v in range(-reach, reach + 1):
                    c = j + v * ds
                    if c - p < 0 or c + p >= W:
                        continue
                    dx[n] = _distance(xs, W, x.shape[2], i0 - p, j0 - p, r - p, c - p, 2 * p + 1)
                    dy[n] = _distance(ys, W, y.shape[2], i0 - p, j0 - p, r - p, c - p, 2 * p + 1)
                    _keep(vy, oy, m, dy[n], n)
                    m = _keep(vx, ox, m, dx[n], n)
                    n += 1
            if m == 0:
                continue
            s = t = 0.0
            for q in range(m):
                s += dx[oy[q]] - dx[ox[q]]
                t += dy[ox[q]] - dy[oy[q]]
            out[0, a, b], out[1, a, b] = abs(s) / m, abs(t) / m
    return out


def spread(f, shape, p, dp):
    """Mean over the patches that cover a pixel."""
    out = f
    for axis, n in enumerate(shape):
        c = np.arange(f.shape[axis]) * dp
        cover = (np.abs(np.arange(n)[:, None] - c[None]) <= p).astype(np.float64)
        cover /= np.maximum(cover.sum(1, keepdims=True), 1)
        out = np.moveaxis(np.tensordot(cover, out, (1, axis)), 0, axis)
    return out


def divided(di, shape, block):
    """The result for the difference map di; block: see Config."""
    if block == 0:
        return finish(di, shape)
    return dict(change_map=enlarge(pca_kmeans(di, block), shape, nearest=True) > 0, difference=enlarge(di, shape))


def run(pair, cfg: Config = Config()) -> dict:
    s = reduction(pair.shape, cfg.working)
    x, y = (shrink(z, s) for z in inputs(pair, cfg))
    levels = _levels(x, y, cfg.patch, cfg.search, cfg.step_search, cfg.step, cfg.k)
    levels = [spread(f, x.shape[:2], cfg.patch, cfg.step) for f in levels]
    return divided(sum(without_outliers(f) if cfg.outliers else f for f in levels) / 2, pair.shape, cfg.block)
