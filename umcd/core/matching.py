"""Modality-independent features, feature points and template matching."""
from __future__ import annotations

import os

import numpy as np
import scipy.fft as sfft
from numba import njit, prange, get_num_threads
from scipy.ndimage import gaussian_filter

WORKERS = int(os.environ.get('OMP_NUM_THREADS', min(os.cpu_count() or 1, 8)))                # threads of scipy.fft


def to_gray01(img: np.ndarray) -> np.ndarray:
    """Mean of the prepared bands, scaled to [0, 1]."""
    g = np.asarray(img, np.float32)
    g = g.mean(2) if g.ndim == 3 else g
    lo, hi = np.percentile(g[::2, ::2], [0.5, 99.5])
    return np.clip((g - lo) / max(hi - lo, 1e-9), 0, 1).astype(np.float32)


def cfog(gray: np.ndarray, orientations: int = 9, sigma: float = 0.8, pre: float = 0.0) -> np.ndarray:
    """Channel features of orientated gradients (Ye et al., 2019): (H, W, orientations), unit L2 norm per pixel."""
    g = gaussian_filter(gray, pre) if pre > 0 else gray
    p = np.pad(g, 1, mode='edge')
    gx = (p[1:-1, 2:] - p[1:-1, :-2]) * 2 + p[:-2, 2:] - p[:-2, :-2] + p[2:, 2:] - p[2:, :-2]
    gy = (p[2:, 1:-1] - p[:-2, 1:-1]) * 2 + p[2:, :-2] - p[:-2, :-2] + p[2:, 2:] - p[:-2, 2:]
    out = np.empty(g.shape + (orientations,), np.float32)
    for k in range(orientations):
        t = np.pi * k / orientations
        out[..., k] = gaussian_filter(np.abs(np.cos(t) * gx + np.sin(t) * gy), sigma)      # independent of the sign of the contrast
    out = (np.roll(out, 1, 2) + 2 * out + np.roll(out, -1, 2)) / 4
    out /= np.sqrt((out ** 2).sum(2, keepdims=True)) + 1e-3 * float(out.max())
    return out


# ------------------------------------------------------------------------------------------- phase congruency and FAST
def phase_congruency(gray: np.ndarray, scales=4, orients=6, min_wave=3.0, mult=1.6, sigma_onf=0.75, g=3.0, k=1.0, cutoff=0.5):
    """Maximum moment of phase congruency (Kovesi), with the parameters of RIFT."""
    h, w = gray.shape
    fy, fx = sfft.fftfreq(h)[:, None].astype(np.float32), sfft.fftfreq(w)[None, :].astype(np.float32)
    rad = np.sqrt(fx ** 2 + fy ** 2)
    rad[0, 0] = 1
    theta = np.arctan2(-fy, fx)
    st, ct = np.sin(theta), np.cos(theta)
    lp = 1 / (1 + (rad / 0.45) ** 30)
    gabor = []
    for s in range(scales):
        f0 = 1 / (min_wave * mult ** s)
        q = np.exp(-np.log(rad / f0) ** 2 / (2 * np.log(sigma_onf) ** 2)) * lp
        q[0, 0] = 0
        gabor.append(q.astype(np.float32))
    im = sfft.fft2(gray.astype(np.float32), workers=WORKERS)
    eps, cov = 1e-4, [np.zeros((h, w), np.float32) for _ in range(3)]
    for o in range(orients):
        a = o * np.pi / orients
        d = np.abs(np.arctan2(st * np.cos(a) - ct * np.sin(a), ct * np.cos(a) + st * np.sin(a)))
        spread = (np.cos(np.minimum(d * orients / 2, np.pi)) + 1) / 2
        E = [sfft.ifft2(im * (gabor[s] * spread), workers=WORKERS) for s in range(scales)]
        A = [np.abs(e) for e in E]
        total = sum(E)
        an = np.sqrt(total.real ** 2 + total.imag ** 2) + eps
        me, mo = total.real / an, total.imag / an
        en = sum(e.real * me + e.imag * mo - np.abs(e.real * mo - e.imag * me) for e in E)
        tau = np.median(A[0][::2, ::2]) / np.sqrt(np.log(4))
        tot = tau * (1 - (1 / mult) ** scales) / (1 - 1 / mult)
        en = np.maximum(en - (tot * np.sqrt(np.pi / 2) + k * tot * np.sqrt((4 - np.pi) / 2)), 0)
        sa, mx = sum(A), np.maximum.reduce(A)
        width = (sa / (mx + eps) - 1) / (scales - 1)
        pc = en / (1 + np.exp((cutoff - width) * g)) / (sa + eps)
        cov[0] += (pc * np.cos(a)) ** 2
        cov[1] += 2 * (pc * np.cos(a)) * (pc * np.sin(a))
        cov[2] += (pc * np.sin(a)) ** 2
    cx, cxy, cy = cov[0] / (orients / 2), cov[1] / (orients / 2), cov[2] / (orients / 2)
    return ((cy + cx + np.sqrt(cxy ** 2 + (cx - cy) ** 2 + eps)) / 2).astype(np.float32)


def feature_points(gray: np.ndarray, n: int, border: int) -> np.ndarray:
    """FAST corners of the phase congruency moment map: the n strongest (row, column)."""
    import cv2
    m = phase_congruency(gray)
    m = np.round(255 * (m - m.min()) / max(m.max() - m.min(), 1e-9)).astype(np.uint8)
    kp = cv2.FastFeatureDetector_create(threshold=1, nonmaxSuppression=True).detect(m)
    p = np.array([(q.pt[1], q.pt[0]) for q in kp]).reshape(-1, 2).round().astype(int)
    r = np.array([q.response for q in kp])
    h, w = gray.shape
    ok = (p[:, 0] >= border) & (p[:, 0] < h - border) & (p[:, 1] >= border) & (p[:, 1] < w - border)
    return p[ok][np.argsort(-r[ok], kind='stable')[:n]]


# ------------------------------------------------------------------------------------------------------- matching
def match_sparse(fx: np.ndarray, fy: np.ndarray, pts: np.ndarray, w: int, r: int, chunk=256) -> np.ndarray:
    """Template matching with the sum of squared differences, in the Fourier domain. Returns the offset (row, column) with the lowest cost."""
    half, size = w // 2, 2 * (w // 2) + 1 + 2 * r
    n = sfft.next_fast_len(size, real=True)
    out = np.empty((len(pts), 2), int)
    for a in range(0, len(pts), chunk):
        q = pts[a:a + chunk]
        t = np.stack([fx[i - half:i + half + 1, j - half:j + half + 1] for i, j in q]).transpose(0, 3, 1, 2)
        s = np.stack([fy[i - half - r:i + half + r + 1, j - half - r:j + half + r + 1] for i, j in q]).transpose(0, 3, 1, 2)
        ft, fs = (sfft.rfft2(z, (n, n), workers=WORKERS) for z in (t, s))
        cross = sfft.irfft2((np.conj(ft) * fs).sum(1), (n, n), workers=WORKERS)[:, :2 * r + 1, :2 * r + 1]
        c = np.pad((s ** 2).sum(1), ((0, 0), (1, 0), (1, 0))).cumsum(1, dtype=np.float64).cumsum(2)
        k = 2 * half + 1
        energy = c[:, k:, k:] - c[:, :-k, k:] - c[:, k:, :-k] + c[:, :-k, :-k]
        ssd = energy - 2 * cross
        b = ssd.reshape(len(q), -1).argmin(1)
        out[a:a + chunk] = np.stack([b // (2 * r + 1) - r, b % (2 * r + 1) - r], 1)
    return out


@njit(parallel=True, fastmath=True, cache=True)
def _dense(fx, fy, half, r, threads):
    """Cost of every offset at every pixel: mean of the squared differences inside the window."""
    H, W, C = fx.shape
    side = 2 * r + 1
    vol = np.empty((side * side, H, W), np.float32)
    for t in prange(threads):
        d = np.empty((H, W), np.float32)
        col = np.empty(W, np.float64)
        cnt = np.empty(W, np.float64)
        for k in range(t, side * side, threads):
            dy, dx = k // side - r, k % side - r
            j0, j1 = max(0, -dx), min(W, W - dx)
            for i in range(H):
                y = i + dy
                if y < 0 or y >= H:
                    for j in range(W):
                        d[i, j] = -1.0
                    continue
                for j in range(j0):
                    d[i, j] = -1.0
                for j in range(j1, W):
                    d[i, j] = -1.0
                for j in range(j0, j1):
                    s = np.float32(0)
                    for q in range(C):
                        e = fx[i, j, q] - fy[y, j + dx, q]
                        s += e * e
                    d[i, j] = s
            # box filter over the overlap: running column sums, then a running sum along the row
            col[:] = 0
            cnt[:] = 0
            for i in range(min(half, H)):
                for j in range(W):
                    if d[i, j] >= 0:
                        col[j] += d[i, j]
                        cnt[j] += 1
            for i in range(H):
                if i + half < H:
                    for j in range(W):
                        if d[i + half, j] >= 0:
                            col[j] += d[i + half, j]
                            cnt[j] += 1
                if i - half - 1 >= 0:
                    for j in range(W):
                        if d[i - half - 1, j] >= 0:
                            col[j] -= d[i - half - 1, j]
                            cnt[j] -= 1
                s, n = 0.0, 0.0
                for j in range(min(half, W)):
                    s += col[j]
                    n += cnt[j]
                for j in range(W):
                    if j + half < W:
                        s += col[j + half]
                        n += cnt[j + half]
                    if j - half - 1 >= 0:
                        s -= col[j - half - 1]
                        n -= cnt[j - half - 1]
                    vol[k, i, j] = s / n if n > 0 else 1e9
    return vol


def match_dense(fx: np.ndarray, fy: np.ndarray, w: int, r: int) -> np.ndarray:
    """Template matching for every pixel, one box filter per offset. Returns the costs ((2 r + 1)^2, H, W)."""
    return _dense(np.ascontiguousarray(fx), np.ascontiguousarray(fy), w // 2, r, get_num_threads())


# ------------------------------------------------------------------------------------------- transformation model
def _project(h, p):
    q = np.c_[p, np.ones(len(p))] @ h.T
    return q[:, :2] / q[:, 2:]


def fit_projective(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares projective model that maps src to dst (normalised direct linear transformation)."""
    def norm(p):
        c = p.mean(0)
        s = np.sqrt(2) / max(np.sqrt(((p - c) ** 2).sum(1)).mean(), 1e-9)
        t = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
        return _project(t, p), t
    a, ta = norm(np.asarray(src, float))
    b, tb = norm(np.asarray(dst, float))
    o, z = np.ones(len(a)), np.zeros((len(a), 3))
    q = np.c_[a, o]
    m = np.concatenate([np.c_[q, z, -b[:, :1] * q], np.c_[z, q, -b[:, 1:] * q]])
    # the last coefficient is fixed to one: ordinary least squares
    h, *_ = np.linalg.lstsq(m[:, :8], -m[:, 8], rcond=None)
    h = np.linalg.solve(tb, np.append(h, 1).reshape(3, 3) @ ta)
    return h / h[2, 2]


def iterative_fit(src: np.ndarray, dst: np.ndarray, tau: float, step: float = 0.01):
    """Fit the model, drop the points with the largest residuals (the share `step`), and repeat until the root mean square residual of the
    remaining points is at most tau. Returns H (dst -> src) and the kept points."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    keep = np.ones(len(src), bool)
    while True:
        h = fit_projective(dst[keep], src[keep])
        e = np.sqrt(((_project(h, dst) - src) ** 2).sum(1))
        if np.sqrt((e[keep] ** 2).mean()) <= tau or keep.sum() <= 20:
            return h, keep
        k = np.flatnonzero(keep)
        keep[k[np.argsort(-e[k])[:max(int(step * len(k)), 1)]]] = False
