"""AGSCC: adaptive graph and structure cycle consistency (Sun et al., IEEE TNNLS 35, 2024).

A graph learned on the superpixels of one image describes its structure. The other image is replaced by the image Z that has this
structure and is close to it, up to a difference that is zero for most superpixels. That difference is the change; a Markov model
turns it into labels. `backward` exchanges the roles of the two images.

Python version of the MATLAB code by Yuli Sun, Copyright (c) 2021 (https://github.com/yulisun/AGSCC), MIT licence, see THIRD_PARTY.md."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.segment import Objects, slic, stack_pair
from ..core.superpixels import inputs, laplacian, probabilistic, segment_vectors, shrink_columns, smallest, solve, sqdist, statistics

INFO = dict(name='AGSCC', venue='IEEE TNNLS 2024', doi='10.1109/TNNLS.2022.3184414', idea='graph-based image regression with a structure constraint',
            code='https://github.com/yulisun/AGSCC')


@dataclass
class Config:
    backward: bool = False             # False: structure of the first image; True: of the second one
    superpixels: int = 5000            # N_s: number of superpixels
    learning: int = 5                  # iterations of the graph learning
    regression: int = 10               # iterations of the regression
    eta: float = 0.5                   # exponent of the weights of the features
    beta: float = 5.0                  # weight of the similarity of the two graphs
    gamma: float = 5.0                 # weight of the cycle consistency
    lam: float = 0.1                   # weight of the sparsity; the larger, the fewer changes
    mu: float = 0.4                    # penalty parameter of the alternating direction method of multipliers (ADMM)
    balance: float = 0.05              # weight of the data in the segmentation; the smaller, the smoother the map
    compactness: float = 0.3           # compactness of the superpixels
    log: bool = True                   # logarithm of SAR images
    bands: tuple | None = None         # ((bands of the first image), (bands of the second one)); None: all
    clip: float = 0.0                  # percent of the pixels of every band that are cut at both ends


def feature_weights(cost, eta):
    c = np.maximum(np.asarray(cost, np.float64), 1e-12)
    return c ** (1 / (eta - 1)) / (c ** (eta / (eta - 1))).sum() ** (1 / eta)


def learn_graph(dist, cfg):
    """dist: (views, N, N). The weights of the views and the graph are estimated in turn."""
    n = dist.shape[1]
    kmax, kmin = int(round(np.sqrt(n))), int(round(np.sqrt(n) / 10))
    w = np.full(len(dist), 1 / len(dist))
    for _ in range(cfg.learning):
        d = np.tensordot(w.astype(np.float32), dist, 1)
        k = np.clip(np.bincount(smallest(d, kmax)[0].ravel(), minlength=n), kmin, kmax)
        s = probabilistic(d, k - 1)
        w = feature_weights([s.multiply(q).sum() for q in dist], cfg.eta)
    return s, k, w


def regress(fx, fy, s, k, w, cfg):
    """fx, fy: (views, bands, N). Returns the difference between the translated image and fy. beta, gamma, lam and mu are multiples of w.sum()."""
    total = w.sum()
    beta, gamma, lam, mu = (total * v for v in (cfg.beta, cfg.gamma, cfg.lam, cfg.mu))
    x, z, delta, dual, wy = fx.copy(), fy.copy(), np.zeros_like(fy), np.zeros_like(fy), w
    dz = np.stack([sqdist(q, q) for q in z])
    s0 = np.asarray(s.todense(), np.float32)
    for it in range(cfg.regression):
        old = delta.copy()
        d = np.tensordot(wy.astype(np.float32), dz, 1) + sum(np.float32(a) * sqdist(q, q) for a, q in zip(w, x)) - 2 * beta * s0
        sz = probabilistic(d, k)
        l1, l2 = laplacian(sz).tocsr(), laplacian(s + sz).tocsr()
        for m in range(len(fx)):
            x[m] = solve(2 * gamma, 4 * w[m], l1, 2 * gamma * fx[m], x[m])
            z[m] = solve(mu, 4 * wy[m], l2, mu * (fy[m] + delta[m]) - dual[m], z[m])
            q = z[m] - fy[m] + dual[m] / mu
            delta[m] = shrink_columns(q, lam / mu)
            dual[m] += mu * (z[m] - fy[m] - delta[m])
        dz = np.stack([sqdist(q, q) for q in z])
        both = s + sz
        wy = feature_weights([both.multiply(q).sum() for q in dz], cfg.eta)
        mu *= 1.1
        if it > 2 and np.linalg.norm(delta - old) < 1e-2 * np.linalg.norm(delta):
            break
    return delta


def run(pair, cfg: Config = Config()) -> dict:
    x, y = inputs(pair, cfg)
    if cfg.backward:
        x, y = y, x
    o = Objects(slic(stack_pair(x, y)[..., :x.shape[2]], cfg.superpixels, cfg.compactness))                   # of the image that gives the structure
    fx, fy = statistics(o, x), statistics(o, y)
    s, k, w = learn_graph(np.stack([sqdist(q, q) for q in fx]), cfg)
    delta = regress(fx, fy, s, k, w, cfg).reshape(-1, o.n)                   # the change vector of every superpixel
    return segment_vectors(o, delta, cfg.balance)
