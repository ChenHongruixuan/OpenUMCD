"""Filter for difference maps: a fully connected conditional random field with two labels (Kraehenbuehl and Koltun, NeurIPS 2011)."""
from __future__ import annotations

import numpy as np
from numba import njit, prange


@njit(fastmath=True, cache=True)
def _row(x, v, i, place, scale, out):
    """Sum over the pixels around every pixel of row i: v, weighted by the distance in the image and in the values. x: (bands, H, W)."""
    B, H, W = x.shape
    reach, d = len(place) - 1, np.empty(W, np.float32)
    out[:] = 0
    for a in range(max(-reach, -i), min(reach, H - 1 - i) + 1):
        for b in range(-reach, reach + 1):
            n, j, k = W - abs(b), max(0, -b), max(0, b)
            q, s, t = d[:n], v[i + a, k:k + n], out[j:j + n]
            q[:] = 0
            for c in range(B):
                u, w = x[c, i, j:j + n], x[c, i + a, k:k + n]
                for p in range(n):
                    e = u[p] - w[p]
                    q[p] += e * e
            g = place[abs(a)] * place[abs(b)]
            for p in range(n):                                                 # exp(-z) as (1 - z / 256) ^ 256
                e = max(np.float32(1) - scale * q[p], np.float32(0))
                e *= e
                e *= e
                e *= e
                e *= e
                e *= e
                e *= e
                e *= e
                e *= e
                t[p] += g * e * s[p]


@njit(parallel=True, cache=True)
def _filter(x, v, place, scale):
    out = np.empty(v.shape, np.float32)
    for i in prange(len(v)):
        _row(x, v, np.int64(i), place, scale, out[i])
    return out


def smooth(d, images, rounds=5, spatial=10.0, width=0.1):
    """Probability of change (H, W) from a difference map d with values from 0 to 1. Pixels that are near each other should get the same label, above all
    if they look alike in the images, a list of (H, W, bands) arrays. rounds: iterations of the mean field approximation; spatial, width: standard
    deviations of the weights, in pixels and in the values of the images, which are scaled to -1 ... 1."""
    import cv2
    x = np.concatenate([np.moveaxis(z, 2, 0) for z in images]).astype(np.float32)
    lo, hi = (f(x, (1, 2), keepdims=True) for f in (np.min, np.max))
    x = np.ascontiguousarray(2 * (x - lo) / np.maximum(hi - lo, 1e-6) - 1)
    place = np.exp(-0.5 * (np.arange(int(2 * spatial) + 1) / spatial) ** 2).astype(np.float32)
    window = np.concatenate([place[:0:-1], place])[:, None]
    near = lambda v: cv2.sepFilter2D(v, -1, window, window, borderType=cv2.BORDER_CONSTANT)
    alike = lambda v: _filter(x, v, place, np.float32(1 / (512 * width ** 2)))
    filters = [(f, 1 / np.sqrt(f(np.ones(d.shape, np.float32)))) for f in (near, alike)]        # with their normalisation
    p = np.clip(d, 1e-6, 1 - 1e-6).astype(np.float32)
    start = np.log(p / (1 - p))
    for _ in range(rounds):
        p = 1 / (1 + np.exp(-start - sum(n * f(n * (2 * p - 1)) for f, n in filters)))
    return p
