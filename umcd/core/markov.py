"""Steps that FPMS, NACCL, CICM and M3CD share: grey images, histogram matching, mixtures and Markov segmentation.

Python versions of the C++ code by Max Mignotte, Copyright (c) 2011 (http://www-labs.iro.umontreal.ca/~mignotte/). For its licence see
THIRD_PARTY.md; the author asks not to use it for commercial purposes without consent."""
from __future__ import annotations

import numpy as np
from numba import njit

from .images import shrink


# -------------------------------------------------------------------------------------------------------------- images
def to_grey8(x, dtype=np.uint8):
    """Rounded to integers from 0 to 255; images that are not 8 bit are scaled between their 0.5th and 99.5th percentile."""
    if dtype != np.uint8:
        lo, hi = np.percentile(x, [0.5, 99.5])
        x = 255 * np.clip((x - lo) / max(hi - lo, 1e-12), 0, 1)
    return np.round(x).astype(np.float32)


def grey8(img):
    """Mean of the bands."""
    x = np.asarray(img, np.float64)
    return to_grey8(x.mean(2) if x.ndim == 3 else x, img.dtype)


def fitted(pair, side, bands=None):
    """Both images with the chosen bands, reduced by the whole number of times that `side` fits into their longer side (0: as they are)."""
    s = max(max(pair.shape) // side, 1) if side else 1
    a, b = bands or (slice(None),) * 2
    return shrink(pair.t1[..., a], s), shrink(pair.t2[..., b], s)


def match_histogram(a, b):
    """a with the histogram of b; both hold integers from 0 to 255."""
    rank = lambda x: np.floor(255 * np.r_[0, np.cumsum(np.bincount(x.astype(np.uint8).ravel(), minlength=256)[1:])] / x.size + 0.5)
    u, v = rank(a), rank(b)
    level = np.searchsorted(v[1:], np.arange(256), side='right') + 1
    level = np.where(level < 256, level, np.arange(256))
    return level[u[a.astype(np.uint8)].astype(np.int64)].astype(np.float32)


def stretch(d, share=0.0005):
    """[0, 255], with a small share of the pixels saturated on each side."""
    d = 255 * (d - d.min()) / max(d.max() - d.min(), 1e-9)
    h = np.bincount(d.astype(np.uint8).ravel(), minlength=256) / d.size
    lo, hi = int(np.argmax(np.cumsum(h) > share)), 255 - int(np.argmax(np.cumsum(h[::-1]) > share))
    return 255 * np.clip((d - lo) / max(hi - lo, 1), 0, 1)


# ------------------------------------------------------------------------------------------------------------- mixture
def mixture(d, steps=14, keep=4):
    """Two normal distributions fitted by EM to values from 0 to 255, the one with the lower mean first: shares, means and variances. The mean
    of the last estimates is returned."""
    v = np.arange(256.0)
    h = np.bincount(np.clip(d, 0, 255).astype(np.uint8).ravel(), minlength=256).astype(np.float64)
    p, m, s2, log = np.array([0.5, 0.5]), np.array([100.0, 200.0]), np.array([100.0, 100.0]), []
    for _ in range(steps):
        f = p * np.exp(-(v[:, None] - m) ** 2 / (2 * s2)) / np.sqrt(2 * np.pi * s2)
        tot = f.sum(1, keepdims=True)
        r = np.where(tot > 0, f / np.maximum(tot, 1e-300), 0.5) * h[:, None]
        n = np.maximum(r.sum(0), 1e-9)
        p, m = n / h.sum(), (v @ r) / n
        s2 = np.maximum(((v[:, None] - m) ** 2 * r).sum(0) / n, 1e-3)
        log.append((p, m, s2))
    p, m, s2 = (np.mean([q[i] for q in log[-keep:]], 0) for i in range(3))
    return (p, m, s2) if m[0] <= m[1] else (p[::-1], m[::-1], s2[::-1])


def gaussian_cost(d, m, s2):
    """Negative logarithm of the likelihood of the two classes, (H, W, 2)."""
    return (np.log(np.sqrt(2 * np.pi * s2)) + (np.floor(d)[..., None] - m) ** 2 / (2 * s2)).astype(np.float32)


# -------------------------------------------------------------------------------------------------------- segmentation
@njit(cache=True)
def iterated_modes(cost, lab, beta, rounds, together=False):
    """Iterated conditional modes for two classes on the 3 x 3 neighbourhood. together: all pixels change at once in a round."""
    H, W = lab.shape
    old = lab.copy() if together else lab
    for _ in range(rounds):
        n = 0
        for i in range(1, H - 1):
            for j in range(1, W - 1):
                ones = 0
                for a in (-1, 0, 1):
                    for b in (-1, 0, 1):
                        ones += old[i + a, j + b]
                ones -= old[i, j]
                new = 1 if cost[i, j, 1] + beta * (8 - ones) < cost[i, j, 0] + beta * ones else 0
                n += new != old[i, j]
                lab[i, j] = new
        if n <= 4:
            break
        if together:
            old[:] = lab
    return lab


def sequential_map(cost, theta, depth=9):
    """Sequential maximum a posteriori labels of two classes on a pyramid; theta: probability that a pixel keeps the label of the level above."""
    x = -cost.astype(np.float64)
    levels = [x - np.logaddexp(x[..., :1], x[..., 1:])]
    a, b = np.log(theta), np.log((1 - theta) / 2)
    while len(levels) <= depth and min(levels[-1].shape[:2]) > 1:
        x = levels[-1]
        x = np.pad(x, ((0, x.shape[0] % 2), (0, x.shape[1] % 2), (0, 0)))
        x = np.logaddexp(a + x, b + np.logaddexp(x[..., :1], x[..., 1:]))
        levels.append(x.reshape(x.shape[0] // 2, 2, x.shape[1] // 2, 2, 2).sum((1, 3)))
    lab = (levels[-1][..., 1] > levels[-1][..., 0]).astype(np.int64)
    for x in levels[-2::-1]:
        p = np.pad(lab, 1, constant_values=-1)
        i, j = np.arange(x.shape[0]), np.arange(x.shape[1])
        up, left = i // 2 + 1, j // 2 + 1                                                       # the pixel above and its nearest two neighbours
        near = ((3, p[np.ix_(up, left)]), (2, p[np.ix_(up + 2 * (i % 2) - 1, left)]), (2, p[np.ix_(up, left + 2 * (j % 2) - 1)]))
        w = np.stack([sum(c * (q == k) for c, q in near) for k in (0, 1)], 2)
        s = x + np.log(theta * w / 7 + (1 - theta) / 2)
        lab = (s[..., 1] > s[..., 0]).astype(np.int64)
    return lab > 0


def without_small_regions(cm, size, rounds=12):
    """Regions of up to `size` pixels go to the surrounding class."""
    import cv2
    x = cm.astype(np.uint8)
    for _ in range(rounds if size > 0 else 0):
        before = x
        for v in (1, 0):
            n, lab, st, _ = cv2.connectedComponentsWithStats((x == v).astype(np.uint8), connectivity=4)
            small = st[:, cv2.CC_STAT_AREA] <= size
            small[0] = False
            x = np.where(small[lab], 1 - v, x).astype(np.uint8)
        if (x == before).all():
            break
    return x > 0
