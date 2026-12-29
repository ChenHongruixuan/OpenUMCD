"""LPEM: locality-preserving energy model (Sun et al., IEEE TNNLS 36, 2025).

Superpixels that are similar in one image should also be similar in the other one if they are unchanged. All such pairs, the links between
adjacent superpixels and the sparsity of changes form one energy for the labels, which is minimised directly: there is no difference image.

Python version of the MATLAB code by Yuli Sun, Copyright (c) 2023 (https://github.com/yulisun/LPEM), MIT licence, see THIRD_PARTY.md."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.graphcut import quadratic
from ..core.segment import Objects, slic, stack_pair
from ..core.superpixels import edge_distances, edge_sigmoid, inputs, neighbours, smallest, sqdist, statistics

INFO = dict(name='LPEM', venue='IEEE TNNLS 2025', doi='10.1109/TNNLS.2024.3401696', idea='energy model that preserves the neighbours in both images',
            code='https://github.com/yulisun/LPEM')


@dataclass
class Config:
    superpixels: int = 5000            # N_s: number of superpixels
    alpha: float = 0.5                 # weight of the pairs of similar superpixels; the larger, the more changes
    beta: float = 5.0                  # weight of the links between adjacent superpixels; the larger, the smoother the map
    compactness: float = 0.3           # compactness of the superpixels
    log: bool = True                   # logarithm of SAR images
    bands: tuple | None = None         # ((bands of the first image), (bands of the second one)); None: all
    clip: float = 0.0                  # percent of the pixels of every band that are cut at both ends


def similar(d):
    """Pairs of a superpixel and one of its most similar superpixels, and the largest distance between them for every superpixel."""
    n = len(d)
    kmax = int(round(np.sqrt(n)))
    i, v = smallest(d, kmax + 1)
    k = np.clip(np.bincount(i.ravel(), minlength=n), int(round(kmax / 10)), kmax + 1)      # as many as it is itself among those of others
    a, b = np.nonzero((np.arange(kmax + 1) < k[:, None]) & (np.arange(kmax + 1) > 0))
    return a, i[a, b], np.take_along_axis(v, k[:, None] - 1, 1)[:, 0]


def run(pair, cfg: Config = Config()) -> dict:
    x, y = inputs(pair, cfg)
    o = Objects(slic(stack_pair(x, y), cfg.superpixels, cfg.compactness))
    fx, fy = (statistics(o, z)[[0, 2]].reshape(-1, o.n) for z in (x, y))                   # mean and median
    dx, dy = sqdist(fx, fx).astype(np.float64), sqdist(fy, fy).astype(np.float64)
    near = [similar(d) for d in (dx, dy)]
    i, j = (np.concatenate([near[0][q], near[1][q]]) for q in (0, 1))
    # how much more two superpixels differ in the other image than the similar ones there do
    excess = np.concatenate([d[a, b] - other[2][a] for (a, b, _), other, d in ((near[0], near[1], dy), (near[1], near[0], dx))])
    kept = np.minimum(excess, 0)
    edges, dist = neighbours(o)
    d = edge_distances(fx, fy, edges)
    w = edge_sigmoid(*d, d[0].mean(), d[1].mean()) / dist
    w = cfg.beta * o.n / 2 * w / w.sum()
    level = np.bincount(i, excess, o.n) + np.bincount(j, excess, o.n)
    alpha, scale = cfg.alpha, o.n / (excess.sum() + kept.sum())
    for _ in range(4):
        # x = 1: unchanged. Costs: 1 for a change, a excess for two unchanged, a kept for two changed superpixels, w for different labels
        a = alpha * scale
        linear = -1 - a * (np.bincount(i, kept, o.n) + np.bincount(j, kept, o.n)) + np.bincount(edges.ravel(), np.repeat(w, 2), o.n)
        changed = ~quadratic(linear, np.concatenate([np.stack([i, j], 1), edges]), np.concatenate([a * (excess + kept), -2 * w]))
        if 0 < changed.mean() < 1:
            break
        alpha = alpha / 2 if changed.all() else alpha * 2
    return dict(change_map=o.paint(changed), difference=o.paint(level - level.min()))
