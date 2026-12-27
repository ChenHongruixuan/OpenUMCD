"""INLPG: improved nonlocal patch based graph (Sun et al., IEEE TGRS 60, 2022).

As in NPSG, the patches that look like a patch in one image should also look like it in the other one. Here the similar patches are searched in
the whole image, and the change levels of the two directions are fused by wavelets: mean of the coarse part, the calmer one of the details.

Python version of the MATLAB code by Yuli Sun (https://github.com/yulisun/INLPG), licence Apache-2.0."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from ..core.images import enlarge, reduction, shrink
from ..core.matching import WORKERS
from ..core.superpixels import inputs, sqdist
from ..core.threshold import binarise
from .npsg import spread

INFO = dict(name='INLPG', venue='IEEE TGRS 2022', doi='10.1109/TGRS.2021.3053571', idea='graph of similar patches in the whole image, wavelet fusion',
            code='https://github.com/yulisun/INLPG')


@dataclass
class Config:
    patch: int = 2                     # p_s: a patch has (2 p_s + 1)^2 pixels
    share: float = 0.01                # similar patches as a share of all patches
    patches: int = 15000               # approximate number of patches; it sets the distance between them
    exponential: bool = False          # True: compare exp(-distance) instead of the distances
    log: bool = True                   # logarithm of SAR images
    bands: tuple | None = None         # ((bands of the first image), (bands of the second one)); None: all
    clip: float = 0.0                  # percent of the pixels of every band that are cut at both ends
    working: float = 3.5e5             # number of pixels at which the method works; larger images are reduced
    classes: int = 2                   # Otsu classes, see core/threshold.py
    close: float = 0.0                 # diameter of the disc of the closing; 1: the side of a square with 1/1500 of the image
    open: float = 0.0                  # the same for the opening by reconstruction


def levels(x, y, k, exponential):
    """Change level of every patch in both images. x, y: (values, patches)."""
    n = x.shape[1]

    def block(i):
        d = [sqdist(z[:, i:i + 128], z) for z in (x, y)]
        near = [np.argpartition(q, k, 1)[:, :k + 1] for q in d]                              # the patch itself is one of them
        out = []
        for q, own, other, z in ((d[0], *near, x), (d[1], *near[::-1], y)):
            v = [np.take_along_axis(q, j, 1).astype(np.float64) for j in (own, other)]
            out.append(np.abs(np.subtract(*((np.exp(-u / len(z)) if exponential else u).mean(1) for u in v))))
        return out

    with ThreadPoolExecutor(WORKERS) as pool:
        return np.concatenate(list(pool.map(block, range(0, n, 128))), 1)


LOW = np.array([0.23037781330885523, 0.7148465705525415, 0.6308807679295904, -0.02798376941698385,
                -0.18703481171888114, 0.030841381835986965, 0.032883011666982945, -0.010597401784997278])     # wavelet db4


def analyse(x):
    """One level of the wavelet transform along the first axis: coarse part and details."""
    h, g = LOW[::-1], LOW * (-1.0) ** (np.arange(8) + 1)
    z = np.pad(x, ((7, 7), *[(0, 0)] * (x.ndim - 1)), mode='symmetric')
    windows = np.lib.stride_tricks.sliding_window_view(z, 8, axis=0)[1::2]
    return windows @ h[::-1], windows @ g[::-1]


def synthesise(a, d, n):
    out = np.zeros((2 * len(a) + 6, *a.shape[1:]))
    for q, (h, g) in enumerate(zip(LOW, (LOW * (-1.0) ** (np.arange(8) + 1))[::-1])):
        out[q:q + 2 * len(a):2] += h * a + g * d
    return out[6:6 + n]


def fuse(a, b, size):
    """Wavelet fusion of two change levels: mean of the coarse parts, details with the smaller energy nearby."""
    import cv2
    parts = []
    for z in (a, b):
        low, high = (analyse(v.swapaxes(0, 1)) for v in analyse(z))
        parts.append([low[0], low[1], high[0], high[1]])
    energy = lambda v: cv2.GaussianBlur(v ** 2, (size, size), 1, borderType=cv2.BORDER_CONSTANT)
    out = [(parts[0][0] + parts[1][0]) / 2] + [np.where(energy(p) <= energy(q), p, q) for p, q in zip(parts[0][1:], parts[1][1:])]
    H, W = a.shape
    return synthesise(synthesise(out[0], out[1], W).swapaxes(0, 1), synthesise(out[2], out[3], W).swapaxes(0, 1), H)


def run(pair, cfg: Config = Config()) -> dict:
    s = reduction(pair.shape, cfg.working)
    x, y = (shrink(z, s) for z in inputs(pair, cfg))
    H, W, p = *x.shape[:2], cfg.patch
    step = max(p, int(np.ceil(np.sqrt(H * W / cfg.patches))))
    rows, cols = (np.arange(0, n + step - 1, step) for n in (H, W))
    pad = lambda z: np.pad(z, ((p, p + step), (p, p + step), (0, 0)), mode='symmetric')
    cut = lambda z: np.lib.stride_tricks.sliding_window_view(pad(z), (2 * p + 1, 2 * p + 1), (0, 1))[np.ix_(rows, cols)].reshape(len(rows) * len(cols), -1).T
    f = levels(cut(x), cut(y), max(int(round(cfg.share * len(rows) * len(cols))), 1), cfg.exponential)
    f = [spread(v.reshape(len(rows), len(cols)), (H, W), max(p, step // 2), step) for v in f]
    di = enlarge(np.maximum(fuse(*f, 2 * step + 1), 0), pair.shape)
    return dict(change_map=binarise(di, np.sqrt(di.size / 1500), cfg), difference=di)
