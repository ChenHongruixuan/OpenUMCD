"""Comparison of affinity matrices: one distance per patch (Luppino et al., IEEE TGRS 57, 2019) and one change level per pixel (Luppino et al.,
IEEE TGRS 60, 2022)."""
from __future__ import annotations

import numpy as np
from numba import njit, prange

from .images import enlarge, shrink


@njit(fastmath=True, cache=True)
def _affinity(p, rows, k):
    """exp(-(d / h)^2) between all pixels of a patch (N, C). h: mean distance of the pixels in rows to their k-th neighbour."""
    n, c = p.shape
    d = np.empty((n, n), np.float32)
    for i in range(n):
        for j in range(i, n):
            t = np.float32(0)
            for q in range(c):
                e = p[i, q] - p[j, q]
                t += e * e
            d[i, j] = d[j, i] = t
    h = 0.0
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
            u = _affinity(x[i:i + w, j:j + w].copy().reshape(w * w, x.shape[2]), rows, 7)
            v = _affinity(y[i:i + w, j:j + w].copy().reshape(w * w, y.shape[2]), rows, 7)
            s = 0.0
            for p in range(w * w):
                for q in range(w * w):
                    s += (u[p, q] - v[p, q]) ** 2
            out[a, b] = np.sqrt(s) / (w * w)
    return out


def _corners(n, w, stride):
    """First pixels of the patches along an image side with n pixels; the last patch ends at the border."""
    return np.unique(np.append(np.arange(0, n - w + 1, stride), n - w))


def _some(w):
    """Pixels of a w x w patch that are used to estimate the kernel width."""
    return np.linspace(0, w * w - 1, min(24, w * w)).astype(np.int64)


def affinity_distance(x, y, w=20, stride=5):
    """Frobenius distance between the affinity matrices of the w x w patches of both images, averaged over the patches that cover a pixel."""
    H, W = x.shape[:2]
    ii, jj, rows = _corners(H, w, stride), _corners(W, w, stride), _some(w)
    f = _affinity_distance(np.ascontiguousarray(x), np.ascontiguousarray(y), w, ii, jj, rows)
    acc = np.zeros((H + 1, W + 1))                                         # 2-D difference array
    for di, dj, s in ((0, 0, 1), (w, 0, -1), (0, w, -1), (w, w, 1)):
        np.add.at(acc, (ii[:, None] + di, jj[None] + dj), s * f)
    cnt = np.zeros((H + 1, W + 1))
    for di, dj, s in ((0, 0, 1), (w, 0, -1), (0, w, -1), (w, w, 1)):
        np.add.at(cnt, (ii[:, None] + di, jj[None] + dj), s)
    tot, n = (z.cumsum(0).cumsum(1)[:H, :W] for z in (acc, cnt))
    return (tot / np.maximum(n, 1)).astype(np.float32)


@njit(parallel=True, cache=True)
def _pixel_change(x, y, w, ii, jj, rows):
    out = np.zeros((len(ii), w, x.shape[1]), np.float32)                   # one strip of the image for every row of patches
    for a in prange(len(ii)):
        i = ii[a]
        for j in jj:
            u = _affinity(x[i:i + w, j:j + w].copy().reshape(w * w, x.shape[2]), rows, 3 * w * w // 4)
            v = _affinity(y[i:i + w, j:j + w].copy().reshape(w * w, y.shape[2]), rows, 3 * w * w // 4)
            for p in range(w * w):
                s = 0.0
                for q in range(w * w):
                    s += abs(u[p, q] - v[p, q])
                out[a, p // w, j + p % w] += s / (w * w)
    return out


def pixel_change(x, y, w=20, stride=5):
    """Mean absolute difference between the affinities of a pixel in both images, averaged over the patches that cover the pixel."""
    H, W = x.shape[:2]
    ii, jj = _corners(H, w, stride), _corners(W, w, stride)
    out, n, m = np.zeros((H, W), np.float32), np.zeros(H), np.zeros(W)
    for i, strip in zip(ii, _pixel_change(np.ascontiguousarray(x), np.ascontiguousarray(y), w, ii, jj, _some(w))):
        out[i:i + w] += strip
        n[i:i + w] += 1
    for j in jj:
        m[j:j + w] += 1
    return (out / (n[:, None] * m)).astype(np.float32)


def change_prior(x, y, w=20, stride=5):
    """Change level (H, W) of every pixel before any training, from 0 to 1. Mean over three scales: patches with sides w / 2 and w, and
    w on images of half the size."""
    small = enlarge(pixel_change(shrink(x, 2), shrink(y, 2), w, stride), x.shape[:2])
    return (pixel_change(x, y, w // 2, stride) + pixel_change(x, y, w, stride) + small) / 3
