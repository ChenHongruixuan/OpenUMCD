"""Similar and dissimilar superpixels: graphs that also contain the neighbours of neighbours, and image regression that keeps both kinds of relations.

Python version of a part of the MATLAB code of CPIT by Yuli Sun, Copyright (c) 2025 (https://github.com/yulisun/CPIT), MIT licence, see
THIRD_PARTY.md."""
from __future__ import annotations

import numpy as np
from numba import njit, prange

from .superpixels import probabilistic, smallest


def furthest(d, k):
    """1 for the k most distant superpixels of every superpixel, otherwise 0. d: distances (N, N)."""
    r = np.zeros(d.shape, np.float32)
    np.put_along_axis(r, smallest(-d, k)[0], 1, 1)
    return r


def relations(d, k, far):
    """Two arrays (N, N), one row for each superpixel: weights of the similar superpixels and of the dissimilar ones. The rows sum to one.

    Similar: the k nearest superpixels, their neighbours and the neighbours of those. Dissimilar: the `far` most distant ones, the ones
    that are distant from a similar superpixel, and the ones that are similar to a distant superpixel. d: distances (N, N)."""
    s = probabilistic(d, np.full(len(d), k - 1)).astype(np.float32).toarray()
    s = s + s @ s + s @ s @ s
    r = furthest(d, min(far, len(d)))
    r = np.sign(r + s @ r + r @ s)
    return s / s.sum(1, keepdims=True), r / r.sum(1, keepdims=True)


@njit(fastmath=True, cache=True)
def _distances(z, i):
    """Squared distances between column i of z (D, N) and all columns."""
    d = np.zeros(z.shape[1], np.float32)
    for q in range(len(z)):
        for j in range(len(d)):
            d[j] += (z[q, i] - z[q, j]) ** 2
    return d


@njit(parallel=True, fastmath=True, cache=True)
def _tension(z, s, r, eps):
    a, b = 0.0, 0.0
    for i in prange(z.shape[1]):
        d, u, v = _distances(z, i), np.float32(0), np.float32(0)
        for j in range(len(d)):
            u += s[i, j] * d[j]
            v += r[i, j] / (eps + d[j])
        a += u
        b += v
    return a, b


@njit(parallel=True, fastmath=True, cache=True)
def _force(z, s, r, eps, pull, push):
    out = np.empty_like(z)
    for i in prange(z.shape[1]):
        w = _distances(z, i)
        for j in range(len(w)):
            d = eps + w[j]
            w[j] = 4 * (pull * s[i, j] - push * r[i, j] / (d * d))
        for q in range(len(z)):
            f = np.float32(0)
            for j in range(len(w)):
                f += w[j] * (z[q, i] - z[q, j])
            out[q, i] = f
    return out


class Springs:
    """Attraction s and repulsion r between the columns of a matrix z (D, N). d_ij: squared distance between two columns."""

    def __init__(self, s, r, eps=0.1):
        self.s, self.r = ((q + q.T).astype(np.float32) / 2 for q in (s, r))
        np.fill_diagonal(self.s, 0)
        np.fill_diagonal(self.r, 0)
        self.eps = np.float32(eps)

    def tension(self, z):
        """sum_ij s_ij d_ij and sum_ij r_ij / (eps + d_ij)."""
        return _tension(z, self.s, self.r, self.eps)

    def force(self, z, pull, push):
        """Derivative of sum_ij pull s_ij d_ij + push r_ij / (eps + d_ij)."""
        return _force(z, self.s, self.r, self.eps, np.float32(pull), np.float32(push))


def descend(z, slope, steps, size=0.01, momentum=0.5):
    """Gradient steps with momentum. slope: function that returns the derivative."""
    v = np.zeros_like(z)
    for _ in range(steps):
        v = momentum * v + (1 - momentum) * slope(z)
        z = z - size * v
    return z.astype(np.float32)


def translate(y, springs, push, cfg, prior):
    """The image z that keeps the relations of the other image and is close to y, up to a difference that is zero for most superpixels.

    y: (D, N). push: weight of the repulsion. prior: Springs between the differences of the superpixels. Fields of cfg: outer, inner, lam, mu,
    together, apart. Returns the difference (D, N)."""
    y = np.ascontiguousarray(y, np.float32)
    z, delta, dual, last = y, np.zeros_like(y), np.zeros_like(y), np.inf
    for t in range(cfg.outer):
        a, b = springs.tension(z)
        if t > 9 and a / b > last:
            break
        last, old, gain = a / b, delta, 1 / (10, 4, 2, 1)[4 * t // cfg.outer]                 # the weights grow in four steps
        z = descend(z, lambda q: springs.force(q, 1, gain * push * last) + cfg.mu * (q - y - delta) + dual, cfg.inner)
        apart = gain * cfg.apart * a / prior.tension(delta)[1]
        delta = descend(delta, lambda q: prior.force(q, gain * cfg.together, apart) + cfg.mu * (q + y - z) - dual
                        + cfg.lam * q / (np.linalg.norm(q, axis=0) + 1e-12), cfg.inner)
        dual = dual + cfg.mu * (z - y - delta)
        if t > 2 and np.linalg.norm(delta - old) < 1e-2 * np.linalg.norm(delta):
            break
    return delta
