"""CICM: circular invariant convolution model (Touati, Mignotte and Dahmane, ASTES Journal 5(5), 2020).

A filter that is the same in all directions maps one image to the other. It is estimated by least squares from all pixels, then once more from
those that look unchanged. The errors of the mapping in both directions are added up and segmented on a pyramid by sequential maximum a posteriori (SMAP).

Python version of the C++ code by the authors (http://www-labs.iro.umontreal.ca/~mignotte/). For its licence see THIRD_PARTY.md; the authors
ask not to use it for commercial purposes without consent."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.images import enlarge
from ..core.markov import fitted, gaussian_cost, mixture, sequential_map, stretch, to_grey8, without_small_regions

INFO = dict(name='CICM', venue='ASTES Journal 2020', doi='10.25046/aj0505155', idea='a convolution filter maps one image to the other',
            code='http://www-labs.iro.umontreal.ca/~mignotte/ResearchMaterial/index.html#CICMMCD')


@dataclass
class Config:
    window: int = 9                    # side of the filter in pixels
    rounds: int = 2                    # estimations of the filter
    saturate: float = 0.01             # share of the pixels that are saturated on both sides of the error map
    theta: float = 0.9                 # probability that a pixel keeps the label of the pyramid level above
    min_region: int = 40               # smaller regions (pixels) are given to the surrounding class
    side: int = 450                    # images are reduced by the whole number of times that this fits into their longer side; 0: never
    bands: tuple | None = None         # ((bands of the first image), (bands of the second one)) that are compared one by one; None: the three
                                       # bands of two colour images, otherwise the mean of the lowest and the highest band


def channels(a, b, bands):
    """Pairs of grey images."""
    kinds = a.dtype, b.dtype
    if bands is None and not (a.shape[2] == b.shape[2] == 3):
        a, b = (((x.max(2).astype(np.float64) + x.min(2)) / 2)[..., None] for x in (a, b))
    return [tuple(to_grey8(x[..., c].astype(np.float64), k) for x, k in zip((a, b), kinds)) for c in range(min(a.shape[2], b.shape[2]))]


def mapped(a, b, keep, w):
    """a after the filter that maps it to b on the pixels `keep`. The centre of the filter is 1, and weights at the same distance from it are equal."""
    import cv2
    (H, W), h = a.shape, w // 2
    lags = [(i, j) for i in range(-h, h + 1) for j in range(-h, h + 1) if (i, j) != (0, 0)]
    use = np.zeros((H, W), bool)
    use[w:H - w, w:W - w] = keep[w:H - w, w:W - w]
    y, x = np.nonzero(use)
    A, r = np.zeros((len(lags),) * 2), np.zeros(len(lags))
    for c in range(0, len(y), 50000):
        i, j = y[c:c + 50000], x[c:c + 50000]
        M = np.stack([a[i + p, j + q] for p, q in lags], 1).astype(np.float64)
        A += M.T @ M
        r += M.T @ (b[i, j] - a[i, j]).astype(np.float64)
    f = np.linalg.lstsq(A, r, rcond=1e-10)[0]
    ring = np.array([p * p + q * q for p, q in lags])
    kernel = np.zeros((w, w))
    kernel[h, h] = 1
    for d in np.unique(ring):
        for k in np.flatnonzero(ring == d):
            kernel[lags[k][0] + h, lags[k][1] + h] = f[ring == d].mean()
    inner = np.zeros((H, W), bool)
    inner[h:H - h, h:W - h] = keep[h:H - h, h:W - h]
    return np.where(inner, cv2.filter2D(a.astype(np.float64), -1, kernel), a)


def error(a, b, keep, w):
    """Absolute error of the mapping from a to b, from 0 to 255."""
    d = np.zeros(a.shape)
    s = slice(w, -w)
    d[s, s] = np.abs(mapped(a, b, keep, w) - b)[s, s]
    return 255 * (d - d.min()) / max(d.max() - d.min(), 1e-9)


def run(pair, cfg: Config = Config()) -> dict:
    a, b = fitted(pair, cfg.side, cfg.bands)
    pairs = channels(a, b, cfg.bands)
    di, keep = np.zeros(a.shape[:2]), np.ones(a.shape[:2], bool)
    for _ in range(cfg.rounds):
        there = np.maximum.accumulate([error(u, v, keep, cfg.window) for u, v in pairs])
        back = np.maximum.accumulate([error(v, u, keep, cfg.window) for u, v in pairs])
        di = stretch(di + there.sum(0) + back.sum(0), cfg.saturate)
        p, m, s2 = mixture(di, 11, keep=1)
        cost = gaussian_cost(di, m, s2) - np.log(p)
        keep = cost[..., 0] <= cost[..., 1]
    cost = gaussian_cost(di, *mixture(di, 11)[1:])
    cm = without_small_regions(sequential_map(cost, cfg.theta), cfg.min_region)
    return dict(change_map=enlarge(cm, pair.shape, nearest=True) > 0, difference=enlarge(di, pair.shape))
