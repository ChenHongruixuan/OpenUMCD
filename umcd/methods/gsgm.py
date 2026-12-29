"""GSGM: global structure graph mapping (Han et al., International Journal of Digital Earth 17, 2024).

A block is compared with many blocks from a large part of the image, in each image separately. If nothing has changed, the most similar blocks of
one image are the most similar ones of the other image too. The change level says how much the similarities and the blocks themselves differ when
the order of one image is replaced by that of the other image.

Written with reference to the paper and the MATLAB code by Te Han (https://github.com/rshante0426/GSGM)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit, prange

from ..core.images import reduction, shrink
from ..core.superpixels import inputs, without_outliers
from ..core.threshold import finish
from .npsg import spread

INFO = dict(name='GSGM', venue='Int. J. Digital Earth 2024', doi='10.1080/17538947.2024.2347457',
            idea='similarity orders of blocks from the whole scene, compared between the images',
            code='https://github.com/rshante0426/GSGM')


@dataclass
class Config:
    patch: int = 3                     # p_s: a block has (2 p_s + 1)^2 pixels
    step: int = 3                      # delta_p: distance between the blocks that get a change level
    spacing: float = 0.1               # distance between the blocks it is compared with, relative to half of the shorter image side
    lam: float = 2.0                   # lambda: the larger, the more the very similar and the very different candidates count
    c1: float = 0.01                   # constants of the similarity
    c2: float = 0.03
    log: bool = True                   # logarithm of SAR images
    bands: tuple | None = None         # ((bands of the first image), (bands of the second one)); None: all
    clip: float = 0.0                  # percent of the pixels of every band that are cut at both ends
    working: float = 6e5               # number of pixels at which the method works; larger images are reduced
    factor: float = 1.5                # the threshold is so many times the mean change level


def blocks(x, p):
    """Mean and variance of the (2 p + 1)^2 pixels around every pixel, all bands together."""
    import cv2
    box = lambda z: cv2.boxFilter(z, -1, (2 * p + 1,) * 2, borderType=cv2.BORDER_REFLECT)
    x, n = x.astype(np.float64), (2 * p + 1) ** 2 * x.shape[2]
    m = box(x.mean(2))
    return m, np.maximum(box((x ** 2).mean(2)) - m * m, 0) * n / (n - 1)


@njit(fastmath=True, cache=True)
def _similarity(m, v, n, w, c1, c2):
    """Structural similarity of two blocks with the means m, n and the variances v, w."""
    return (2 * m * n + c1) * (np.sqrt(v * w) + c2) / ((m * m + n * n + c1) * (v + w + c2))


@njit(cache=True)
def _row(m, v, i, p, dp, ds, lam, c1, c2, out):
    """Change levels of the blocks in row i of the images, written to out (2, columns). m, v: from blocks(), (2, H, W)."""
    H, W = m.shape[1:]
    rows = [r for r in range(i % ds, H - p, ds) if r >= p and abs(r - i) <= H // 2 - p]
    most = len(rows) * (W // ds + 1)
    mean, var, s, order = np.empty((2, most)), np.empty((2, most)), np.empty((2, most)), np.empty((2, most), np.int64)
    for b in range(out.shape[1]):
        j = b * dp
        i0, j0 = min(max(i, p), H - 1 - p), min(max(j, p), W - 1 - p)
        for t in range(2):
            n = 0
            for r in rows:
                for c in range(j % ds, W - p, ds):
                    if c >= p and abs(c - j) <= W // 2 - p:
                        mean[t, n], var[t, n] = m[t, r, c], v[t, r, c]
                        s[t, n] = _similarity(m[t, i0, j0], v[t, i0, j0], mean[t, n], var[t, n], c1, c2)
                        n += 1
            order[t, :n] = np.argsort(-s[t, :n])
        if n == 0:
            continue
        for t in range(2):
            centre, similarities, others = s[t, :n].mean(), 0.0, 0.0
            for k in range(n):
                q, r = order[t, k], order[1 - t, k]                            # the candidates in place k of the two orders
                u, w = np.exp(lam * abs(s[t, q] - centre)), np.exp(lam * abs(s[t, r] - centre))
                similarities += abs(w * s[t, r] - u * s[t, q])
                others += u * _similarity(mean[t, q], var[t, q], mean[t, r], var[t, r], c1, c2)
            out[t, b] = (similarities - others) / n + np.exp(lam)


@njit(parallel=True, cache=True)
def _levels(m, v, p, dp, ds, lam, c1, c2):
    """Change levels of the blocks in both images (rows, 2, columns)."""
    H, W = m.shape[1:]
    out = np.zeros(((H + dp - 1) // dp, 2, (W + dp - 1) // dp))
    for a in prange(len(out)):
        _row(m, v, a * dp, p, dp, ds, lam, c1, c2, out[a])
    return out


def run(pair, cfg: Config = Config()) -> dict:
    s = reduction(pair.shape, cfg.working)
    x, y = (shrink(z, s) for z in inputs(pair, cfg))
    m, v = (np.stack(z) for z in zip(blocks(x, cfg.patch), blocks(y, cfg.patch)))
    f = _levels(m, v, cfg.patch, cfg.step, max(int(cfg.spacing * min(m.shape[1:]) / 2), 1), cfg.lam, cfg.c1, cfg.c2)
    maps = [without_outliers(spread(f[:, t], x.shape[:2], cfg.patch, cfg.step)) for t in range(2)]
    di = sum((z - z.min()) / max(z.max() - z.min(), 1e-12) for z in maps) / 2
    return finish((di - di.min()) / max(di.max() - di.min(), 1e-12), pair.shape, lambda z: cfg.factor * z.mean())
