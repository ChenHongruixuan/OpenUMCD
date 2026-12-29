"""RIEM: rules-induced energy model (Sun et al., ISPRS JPRS 230, 2025).

If two superpixels are similar in one image and dissimilar in the other one, at least one of them has changed. If they are similar in both images,
they probably have the same label. Such rules for all pairs of similar and of dissimilar superpixels, the smoothness of the change map and the
sparsity of changes form one energy. It is minimised over change scores between 0 and 1, and then, starting from them, over labels. Implemented
from the paper."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from ..core.relations import relations
from ..core.segment import Objects, slic, stack_pair
from ..core.superpixels import edge_sigmoid, inputs, neighbours, sqdist, statistics
from ..core.threshold import otsu

INFO = dict(name='RIEM', venue='ISPRS JPRS 2025', doi='10.1016/j.isprsjprs.2025.09.009', idea='energy model with rules for pairs of superpixels',
            code='https://github.com/yulisun/RIEM')


@dataclass
class Config:
    superpixels: int = 2500            # N_s: number of superpixels
    labels: bool = True                # True: the energy is minimised over labels in the end; False: Otsu threshold of the change scores
    alpha: float = 15.0                # weight of the smoothness
    beta: float = 1.0                  # weight of the sparsity; the larger, the fewer changes
    sweeps: int = 100                  # largest number of passes over all superpixels
    compactness: float = 0.3           # compactness of the superpixels
    log: bool = True                   # logarithm of SAR images
    bands: tuple | None = None         # ((bands of the first image), (bands of the second one)); None: all
    clip: float = 0.0                  # percent of the pixels of every band that are cut at both ends


def rules(dx, dy, x, y):
    """Costs (N, N) of two unchanged superpixels and of two different labels. dx, dy: distances; x, y: (similar, dissimilar) in both images."""
    both = x[0] & y[0]
    keep = both * (np.exp(-dy) + np.exp(-dx))                                              # similar in both images: the same label
    b1 = (x[0] & ~y[0]) * dy + (y[0] & ~x[0]) * dx                                         # similar in one image only
    b2 = (x[1] & y[0]) * np.exp(-dy) + (y[1] & x[0]) * np.exp(-dx)                         # dissimilar in one image, similar in the other one
    return b1 + b1.sum() / max(b2.sum(), 1e-12) * b2, keep


@njit(fastmath=True, cache=True)
def minimise(b, w, beta, p, labels, sweeps):
    """Minimum of sum_ij b_ij (1 - p_i)(1 - p_j) / 2 + w_ij (p_i - p_j)^2 / 2 + beta sum_i p_i, one p_i after the other. b, w: symmetric (N, N)."""
    n = len(p)
    for _ in range(sweeps):
        moved = 0.0
        for i in range(n):
            pull, push, total = np.float32(0), np.float32(0), np.float32(0)
            for j in range(n):
                push += b[i, j] * (1 - p[j])
                pull += w[i, j] * p[j]
                total += w[i, j]
            if labels:
                new = np.float32(push - beta > total - 2 * pull)
            else:
                new = min(max((push - beta + 2 * pull) / (2 * total), np.float32(0)), np.float32(1))
            moved = max(moved, abs(new - p[i]))
            p[i] = new
        if moved < 1e-5:
            break
    return p


def run(pair, cfg: Config = Config()) -> dict:
    x, y = inputs(pair, cfg)
    o = Objects(slic(stack_pair(x, y), cfg.superpixels, cfg.compactness))
    fx, fy = (statistics(o, z)[[0, 2]].reshape(-1, o.n) for z in (x, y))                   # mean and median
    dx, dy = np.sqrt(sqdist(fx, fx)), np.sqrt(sqdist(fy, fy))
    k = int(round(np.sqrt(o.n)))
    gx, gy = ([q > 0 for q in relations(d, k, 5 * k)] for d in (dx, dy))
    for g in (*gx, *gy):
        np.fill_diagonal(g, False)
    b, w = rules(dx, dy, gx, gy)
    edges, dist = neighbours(o)
    i, j = edges.T
    rx, ry = ((d[near].mean() + d[far].mean()) / 2 for d, (near, far) in ((dx, gx), (dy, gy)))
    s = edge_sigmoid(dx[i, j], dy[i, j], rx, ry) / dist
    s *= w.sum() / (2 * s.sum())                                                           # the links between adjacent superpixels weigh as much as the others
    w[i, j] += s
    w[j, i] += s
    total = b.sum()
    b, w = (b + b.T).astype(np.float32), (cfg.alpha * total / w.sum() * (w + w.T) / 2).astype(np.float32)
    level = b.sum(1)
    p = minimise(b, w, np.float32(cfg.beta * total / o.n / 16), level / level.max(), False, cfg.sweeps)
    changed = p > otsu(p)
    if cfg.labels:
        changed = minimise(b, w, np.float32(cfg.beta * total / o.n), changed.astype(np.float32), True, cfg.sweeps) > 0
    return dict(change_map=o.paint(changed), difference=o.paint(p))
