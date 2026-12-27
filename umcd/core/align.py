"""Linear alignment of two modalities: both images get the same channels, signs and scales."""
from __future__ import annotations

import numpy as np


def trimmed_cca(mx: np.ndarray, my: np.ndarray, w: np.ndarray, keep: float = 0.8, reg: float = 1e-2, iters: int = 5):
    """Canonical correlation analysis of object means, trimmed to the share `keep` of the area that fits best.

    Returns fx, fy (functions that project (..., C) arrays) and the canonical correlations. Every variate is weighted by its correlation."""
    w0 = w / w.sum()
    w = w0.copy()
    for t in range(iters + 1):
        w = w / w.sum()
        cx, cy = w @ mx, w @ my
        X, Y = mx - cx, my - cy
        sxx, syy, sxy = (w[:, None] * X).T @ X, (w[:, None] * Y).T @ Y, (w[:, None] * X).T @ Y
        sxx += reg * np.trace(sxx) / len(sxx) * np.eye(len(sxx))
        syy += reg * np.trace(syy) / len(syy) * np.eye(len(syy))
        lx, ly = np.linalg.cholesky(sxx), np.linalg.cholesky(syy)
        u, s, vt = np.linalg.svd(np.linalg.solve(lx, sxy) @ np.linalg.inv(ly).T, full_matrices=False)
        s = np.minimum(s, 0.999)
        a, b = np.linalg.solve(lx.T, u), np.linalg.solve(ly.T, vt.T)
        if t < iters:
            z = ((X @ a - Y @ b) ** 2 / (2 * (1 - s) + 1e-2)).sum(1)
            k = np.argsort(z)
            k = k[np.cumsum(w0[k]) <= keep]
            w = np.zeros_like(w0)
            w[k] = w0[k]
    return (lambda x: (x - cx) @ (a * s)), (lambda y: (y - cy) @ (b * s)), s


def band_match(mx: np.ndarray, my: np.ndarray, w: np.ndarray, keep: float = 0.8, iters: int = 5):
    """Pair every band of the image with more bands with the band of the other image that has the highest absolute correlation, and
    standardise both with trimmed statistics. Returns the two functions that do this to (..., C) arrays."""
    swap = mx.shape[1] > my.shape[1]
    a, b = (my, mx) if swap else (mx, my)
    w0 = w / w.sum()
    w = w0.copy()
    for t in range(iters + 1):
        w = w / w.sum()
        ca, cb = w @ a, w @ b
        sa, sb = np.sqrt(w @ (a - ca) ** 2) + 1e-9, np.sqrt(w @ (b - cb) ** 2) + 1e-9
        r = (w[:, None] * (a - ca) / sa).T @ ((b - cb) / sb)
        j = np.abs(r).argmax(0)
        s = np.where(r[j, np.arange(b.shape[1])] < 0, -1.0, 1.0)
        if t < iters:
            k = np.argsort((((a - ca)[:, j] / sa[j] * s - (b - cb) / sb) ** 2).mean(1))
            k = k[np.cumsum(w0[k]) <= keep]
            w = np.zeros_like(w0)
            w[k] = w0[k]
    f, g = (lambda z: (z - ca)[..., j] / sa[j] * s), (lambda z: (z - cb) / sb)
    return (g, f) if swap else (f, g)


def align(x: np.ndarray, y: np.ndarray, objects, keep: float = 0.8, how: str = 'both'):
    """Aligned versions of two prepared images with the same number of channels. how: 'cca' (canonical variates), 'band' (matched bands) or
    'both' (the two sets stacked, each with a total variance of one)."""
    mx, my, w = objects.mean(x), objects.mean(y), objects.size.astype(float)
    xs, ys = [], []
    if how in ('cca', 'both'):
        f, g, rho = trimmed_cca(mx, my, w, keep)
        c = 1 / np.sqrt((rho ** 2).sum())
        xs.append(f(x) * c)
        ys.append(g(y) * c)
    if how in ('band', 'both'):
        f, g = band_match(mx, my, w, keep)
        c = 1 / np.sqrt(max(x.shape[2], y.shape[2]))
        xs.append(f(x) * c)
        ys.append(g(y) * c)
    return np.concatenate(xs, 2).astype(np.float32), np.concatenate(ys, 2).astype(np.float32)
