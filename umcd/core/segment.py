"""Co-segmentation of an image pair with SLIC, and object-level helpers."""
from __future__ import annotations

import numpy as np
from numba import njit, prange


# ---------------------------------------------------------------------------------------------------------------- SLIC
@njit(parallel=True, fastmath=True, cache=True)
def _assign(x, cy, cx, cf, step, ratio, lab, ny, nx):
    """Nearest cluster centre among the 3 x 3 surrounding grid cells."""
    h, w, c = x.shape
    s2 = ratio / (step * step)
    for i in prange(h):
        gi = min(int(i / step), ny - 1)
        for j in range(w):
            gj = min(int(j / step), nx - 1)
            best, arg = 1e30, -1
            for a in range(max(gi - 1, 0), min(gi + 2, ny)):
                for b in range(max(gj - 1, 0), min(gj + 2, nx)):
                    k = a * nx + b
                    dy, dx = i - cy[k], j - cx[k]
                    d = (dy * dy + dx * dx) * s2
                    if d < best:
                        for q in range(c):
                            t = x[i, j, q] - cf[k, q]
                            d += t * t
                        if d < best:
                            best, arg = d, k
            lab[i, j] = arg


@njit(cache=True)
def _update(x, lab, k):
    h, w, c = x.shape
    n = np.zeros(k)
    cy, cx, cf = np.zeros(k), np.zeros(k), np.zeros((k, c))
    for i in range(h):
        for j in range(w):
            l = lab[i, j]
            n[l] += 1
            cy[l] += i
            cx[l] += j
            for q in range(c):
                cf[l, q] += x[i, j, q]
    for l in range(k):
        if n[l] > 0:
            cy[l] /= n[l]
            cx[l] /= n[l]
            for q in range(c):
                cf[l, q] /= n[l]
    return n, cy, cx, cf


@njit(cache=True)
def _connect(lab, min_size):
    """Split labels into 4-connected components, numbered from 0, and give components below min_size to a neighbouring component."""
    h, w = lab.shape
    out = np.full((h, w), -1, np.int32)
    sy, sx = np.empty(h * w, np.int32), np.empty(h * w, np.int32)
    new = 0
    for i in range(h):
        for j in range(w):
            if out[i, j] >= 0:
                continue
            l, head, tail, adj = lab[i, j], 0, 1, -1
            sy[0], sx[0] = i, j
            out[i, j] = new
            if j > 0:
                adj = out[i, j - 1]
            elif i > 0:
                adj = out[i - 1, j]
            while head < tail:
                y, z = sy[head], sx[head]
                head += 1
                for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                    yy, xx = y + dy, z + dx
                    if 0 <= yy < h and 0 <= xx < w and out[yy, xx] < 0 and lab[yy, xx] == l:
                        out[yy, xx] = new
                        sy[tail], sx[tail] = yy, xx
                        tail += 1
            if tail < min_size and adj >= 0:
                for q in range(tail):
                    out[sy[q], sx[q]] = adj
            else:
                new += 1
    return out


def slic(x: np.ndarray, n_seg: int, compactness: float = 0.3, iters: int = 10) -> np.ndarray:
    """SLIC superpixels for any number of bands. x: (H, W, C) float, bands of a comparable scale. compactness: weight of the spatial distance
    against the band differences. Returns labels from 0 to n - 1."""
    x = np.ascontiguousarray(x, np.float32)
    h, w, c = x.shape
    step = np.sqrt(h * w / n_seg)
    ny, nx = max(int(round(h / step)), 1), max(int(round(w / step)), 1)
    step = max(h / ny, w / nx)
    gy, gx = np.meshgrid((np.arange(ny) + 0.5) * h / ny, (np.arange(nx) + 0.5) * w / nx, indexing='ij')
    cy, cx = gy.ravel(), gx.ravel()
    cf = x[cy.astype(int), cx.astype(int)].astype(np.float64)
    lab = np.empty((h, w), np.int32)
    for _ in range(iters):
        _assign(x, cy, cx, cf, step, float(compactness) ** 2 * c, lab, ny, nx)
        n, cy2, cx2, cf2 = _update(x, lab, ny * nx)
        keep = n > 0
        cy, cx = np.where(keep, cy2, cy), np.where(keep, cx2, cx)
        cf = np.where(keep[:, None], cf2, cf)
    return _connect(lab, max(int(0.25 * step * step), 1))


def stack_pair(a: np.ndarray, b: np.ndarray, smooth: float = 0.0) -> np.ndarray:
    """Stack two images for the co-segmentation; both have the same total weight."""
    from scipy.ndimage import gaussian_filter
    out = []
    for x in (a, b):
        x = np.asarray(x, np.float32)
        if smooth > 0:
            x = gaussian_filter(x, (smooth, smooth, 0))
        flat = x.reshape(-1, x.shape[2])
        out.append((x - flat.mean(0)) / np.maximum(flat.std(0), 1e-9) / np.sqrt(x.shape[2]))
    return np.concatenate(out, 2)


# ------------------------------------------------------------------------------------------------------ object helpers
class Objects:
    """Pixels grouped by object: order[ptr[i]:ptr[i + 1]] are the flat pixel indices of object i."""

    def __init__(self, lab: np.ndarray):
        self.lab = lab
        flat = lab.ravel()
        self.n = int(flat.max()) + 1
        self.size = np.bincount(flat, minlength=self.n)
        self.order = np.argsort(flat, kind='stable')
        self.ptr = np.concatenate([[0], np.cumsum(self.size)])

    def mean(self, img: np.ndarray) -> np.ndarray:
        x = np.asarray(img)
        x = x.reshape(self.lab.size, -1)
        f = self.lab.ravel()
        return np.stack([np.bincount(f, weights=x[:, q], minlength=self.n) for q in range(x.shape[1])], 1) / self.size[:, None]

    def centres(self) -> np.ndarray:
        h, w = self.lab.shape
        yy, xx = np.divmod(np.arange(h * w), w)
        f = self.lab.ravel()
        return np.stack([np.bincount(f, weights=yy, minlength=self.n), np.bincount(f, weights=xx, minlength=self.n)], 1) / self.size[:, None]

    def paint(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(values)[self.lab]

    def sample(self, v: int, rng: np.random.Generator) -> np.ndarray:
        """(n, v) flat pixel indices: a random subset for objects above v pixels, every pixel repeated evenly for smaller ones."""
        keys = rng.random(self.lab.size)
        order = np.lexsort((keys, self.lab.ravel()))
        pos = np.arange(v)[None, :] % self.size[:, None]
        return order[self.ptr[:-1, None] + pos]


def adjacency(lab: np.ndarray) -> np.ndarray:
    """(E, 2) pairs i < j of objects that touch (8-neighbourhood)."""
    p = []
    for a, b in ((lab[:, :-1], lab[:, 1:]), (lab[:-1], lab[1:]), (lab[:-1, :-1], lab[1:, 1:]), (lab[:-1, 1:], lab[1:, :-1])):
        m = a != b
        p.append(np.stack([np.minimum(a[m], b[m]), np.maximum(a[m], b[m])], 1))
    p = np.concatenate(p).astype(np.int64)
    n = int(lab.max()) + 1
    code = np.unique(p[:, 0] * n + p[:, 1])
    return np.stack([code // n, code % n], 1)
