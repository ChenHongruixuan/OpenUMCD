"""Affinity matrix distance of Luppino et al. (IEEE TGRS 57, 2019)."""
from __future__ import annotations

import numpy as np
from numba import njit, prange


@njit(fastmath=True, cache=True)
def _affinity(p, rows):
    """exp(-(d / h)^2) between all pixels of a patch (N, C). h: mean distance of the pixels in rows to their K-th neighbour, K = 3/4 N."""
    n, c = p.shape
    d = np.empty((n, n), np.float32)
    for i in range(n):
        for j in range(i, n):
            t = np.float32(0)
            for q in range(c):
                e = p[i, q] - p[j, q]
                t += e * e
            d[i, j] = d[j, i] = t
    k, h = 3 * n // 4, 0.0
    for i in rows:
        h += np.sqrt(np.partition(d[i], k)[k])
    h = max(h / len(rows), 1e-6) ** 2
    return np.exp(-d / h)


@njit(parallel=True, cache=True)
def _affinity_distance(x, y, w, ii, jj, rows):
    out = np.zeros((len(ii), len(jj)), np.float32)
    for a in prange(len(ii)):
        for b in range(len(jj)):
            i, j = ii[a], jj[b]
            u = _affinity(x[i:i + w, j:j + w].copy().reshape(w * w, x.shape[2]), rows)
            v = _affinity(y[i:i + w, j:j + w].copy().reshape(w * w, y.shape[2]), rows)
            s = 0.0
            for p in range(w * w):
                for q in range(w * w):
                    s += (u[p, q] - v[p, q]) ** 2
            out[a, b] = np.sqrt(s) / (w * w)
    return out


def affinity_distance(x, y, w=20, stride=5):
    """Frobenius distance between the affinity matrices of the w x w patches of both images, averaged over the patches that cover a pixel."""
    H, W = x.shape[:2]
    grid = lambda n: np.unique(np.append(np.arange(0, n - w + 1, stride), n - w))
    ii, jj = grid(H), grid(W)
    rows = np.linspace(0, w * w - 1, min(24, w * w)).astype(np.int64)
    f = _affinity_distance(np.ascontiguousarray(x), np.ascontiguousarray(y), w, ii, jj, rows)
    acc = np.zeros((H + 1, W + 1))                                         # 2-D difference array
    for di, dj, s in ((0, 0, 1), (w, 0, -1), (0, w, -1), (w, w, 1)):
        np.add.at(acc, (ii[:, None] + di, jj[None] + dj), s * f)
    cnt = np.zeros((H + 1, W + 1))
    for di, dj, s in ((0, 0, 1), (w, 0, -1), (0, w, -1), (w, w, 1)):
        np.add.at(cnt, (ii[:, None] + di, jj[None] + dj), s)
    tot, n = (z.cumsum(0).cumsum(1)[:H, :W] for z in (acc, cnt))
    return (tot / np.maximum(n, 1)).astype(np.float32)
