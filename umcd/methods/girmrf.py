"""GIR-MRF: structured graph based image regression and Markov segmentation (Sun et al., ISPRS JPRS 185, 2022).

A graph is learned on the superpixels of one image. It links every superpixel to similar ones, and every superpixel can be written as a
combination of the linked ones. The other image is replaced by an image that has both properties and is close to it, up to a difference that is zero
for most superpixels. Mixtures of Gaussians for the differences of changed and of unchanged superpixels and a Markov model give the labels.
`backward` exchanges the roles of the two images.

Python version of the MATLAB code by Yuli Sun, Copyright (c) 2021 (https://github.com/yulisun/GIR-MRF), MIT licence, see THIRD_PARTY.md. The
segmentation is implemented from the paper."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.graphcut import two_labels
from ..core.segment import Objects, slic, stack_pair
from ..core.superpixels import edge_agreement, inputs, laplacian, neighbours, probabilistic, shrink_columns, smallest, solve, sqdist, statistics
from ..core.threshold import otsu

INFO = dict(name='GIR-MRF', venue='ISPRS JPRS 2022', doi='10.1016/j.isprsjprs.2022.01.004', idea='image regression with a learned graph, Gaussian mixtures and a Markov model',
            code='https://github.com/yulisun/GIR-MRF')


@dataclass
class Config:
    backward: bool = False             # False: structure of the first image; True: of the second one
    superpixels: int = 5000            # N_s: number of superpixels
    learning: int = 5                  # iterations of the graph learning
    regression: int = 10               # iterations of the regression
    beta: float = 1.0                  # weight of the errors when a superpixel is written as a combination of others
    lam: float = 0.1                   # weight of the sparsity; the larger, the fewer changes
    mu: float = 0.4                    # penalty parameter of the alternating direction method of multipliers (ADMM)
    gaussians: int = 5                 # largest number of Gaussians for each of the two classes
    rounds: int = 5                    # rounds of Gaussian mixtures and labels
    balance: float = 0.025             # eta: weight of the data in the segmentation; the smaller, the smoother the map
    compactness: float = 0.3           # compactness of the superpixels
    log: bool = True                   # logarithm of SAR images
    bands: tuple | None = None         # ((bands of the first image), (bands of the second one)); None: all
    clip: float = 0.0                  # percent of the pixels of every band that are cut at both ends
    seed: int = 0                      # of the random numbers


def learn_graph(x, cfg):
    """x: features (D, N). Weights (N, N) of the linked superpixels, the rows sum to one."""
    n, mu, xx = x.shape[1], cfg.mu, x @ x.T
    d = sqdist(x, x)
    k = int(round(np.sqrt(n))) + 1
    k = np.clip(np.bincount(smallest(d, k)[0].ravel(), minlength=n), int(round(k / 10)) + 1, k) - 1
    inv = np.linalg.inv(np.eye(len(x)) + xx)
    g, q, z, errors, dual = None, 0, np.zeros_like(x), np.zeros_like(x), np.zeros((n, len(x)))
    for it in range(cfg.learning):                                                         # g: sparse weights; g + q x: weights that combine x into z, close to x
        e = (errors + mu * (x - z)) / (2 * cfg.beta + mu)
        p = d + ((dual - mu * q) @ x).astype(np.float32)
        if g is not None:
            p -= np.float32(mu) * g.astype(np.float32).toarray()
        old, g = g, probabilistic(p, k)
        b = (x - e).T + (errors.T + dual) / mu
        q = b - (g @ x.T + b @ xx) @ inv
        z = (g @ x.T).T + xx @ q.T
        dual = dual - mu * q
        errors = errors + mu * (x - z - e)
        if it > 2 and np.sqrt((g - old).power(2).sum()) < 1e-3 * np.sqrt(old.power(2).sum()):
            break
    return g


def regress(y, g, cfg):
    """The difference between the translated image and y, both (D, N)."""
    from scipy.sparse import identity
    mu, lap = cfg.mu, laplacian(g).tocsr()
    m = (identity(y.shape[1]) - g.T).tocsr()
    z, delta, r, r2 = y, np.zeros_like(y), np.zeros_like(y), np.zeros_like(y)
    for it in range(cfg.regression):
        old = delta
        e = (r2 + mu * (m.T @ z.T).T) / (2 * cfg.beta + mu)
        delta = shrink_columns(z - y + r / mu, cfg.lam / mu)
        z = solve(mu, 4, lap, mu * (delta + y) - r + (m @ (mu * e - r2).T).T, z, np.sqrt(mu) * m)
        r = r + mu * (z - y - delta)
        r2 = r2 + mu * ((m.T @ z.T).T - e)
        if it > 2 and np.linalg.norm(delta - old) < 1e-2 * np.linalg.norm(delta):
            break
    return delta


def mixture(x, member):
    """Costs (N, K) of the rows of x under the Gaussians that describe the groups of rows with the same number in member; -1: in no group."""
    out = []
    for k in np.unique(member[member >= 0]):
        z = x[member == k]
        v = np.maximum(z.var(0), 1e-12)
        out.append((((x - z.mean(0)) ** 2 / v + np.log(2 * np.pi * v)).sum(1)) / 2 - np.log(len(z) / (member >= 0).sum()))
    return np.stack(out, 1)


def segment(delta, similarity, edges, cfg):
    """Labels from Gaussian mixtures of the change vectors of both classes, which are estimated again after every cut."""
    from sklearn.cluster import KMeans
    x, level = delta.T, (delta ** 2).sum(0)
    changed = level > otsu(level, 256)
    parts = max(min(cfg.gaussians, len(delta), len(x) // 1000), 1)
    member = [np.full(len(x), -1) for _ in range(2)]
    for c, m in zip((~changed, changed), member):
        m[c] = KMeans(min(parts, len(np.unique(x[c], axis=0))), n_init=10, random_state=cfg.seed).fit_predict(x[c])
    for _ in range(cfg.rounds):
        costs = [mixture(x, m) for m in member]
        old, changed = changed, two_labels(cfg.balance * costs[0].min(1), cfg.balance * costs[1].min(1), edges, 2 * (1 - cfg.balance) * similarity)
        if (changed == old).all() or changed.all() or not changed.any():
            break
        member = [np.where(c, q.argmin(1), -1) for c, q in zip((~changed, changed), costs)]
    return changed


def run(pair, cfg: Config = Config()) -> dict:
    x, y = inputs(pair, cfg)
    o = Objects(slic(stack_pair(x, y), cfg.superpixels, cfg.compactness))
    if cfg.backward:
        x, y = y, x
    fx, fy = (statistics(o, z).reshape(-1, o.n) for z in (x, y))
    delta = regress(fy, learn_graph(fx, cfg), cfg)
    edges, dist = neighbours(o)
    changed = segment(delta, edge_agreement(fx, fy, edges, dist), edges, cfg)
    return dict(change_map=o.paint(changed), difference=o.paint((delta ** 2).sum(0)))
