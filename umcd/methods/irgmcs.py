"""IRG-McS: iterative robust graph and Markov co-segmentation (Sun et al., IEEE TIP 30, 2021).

Every superpixel is linked to its most similar superpixels in each image. The change level says how much less similar the neighbours
found in the other image are. A Markov model on the superpixels turns the levels into labels, and superpixels labelled as changed
are no longer used as neighbours in the next iteration.

Python version of the MATLAB code by Yuli Sun (https://github.com/yulisun/IRG-McS), licence Apache-2.0."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.segment import Objects, slic, stack_pair
from ..core.superpixels import edge_similarity, inputs, neighbours, segmentation, smallest, sqdist, statistics, without_outliers

INFO = dict(name='IRG-McS', venue='IEEE TIP 2021', doi='10.1109/TIP.2021.3093766', idea='iterative superpixel graphs and Markov co-segmentation',
            code='https://github.com/yulisun/IRG-McS')


@dataclass
class Config:
    superpixels: int = 5000            # N_s: number of superpixels
    iterations: int = 6                # rounds of graph and segmentation
    balance: float = 0.05              # lambda: weight of the data in the segmentation; the smaller, the smoother the map
    compactness: float = 0.3           # compactness of the superpixels
    log: bool = True                   # logarithm of SAR images
    bands: tuple | None = None         # ((bands of the first image), (bands of the second one)); None: all
    clip: float = 0.0                  # percent of the pixels of every band that are cut at both ends


def degrees(dx, dy, kmax, kmin):
    """Number of neighbours of every superpixel: how often it is itself a neighbour, within limits."""
    n = len(dx)
    return np.minimum(*(np.clip(np.bincount(smallest(d, kmax + 1)[0].ravel(), minlength=n), kmin, kmax + 1) for d in (dx, dy)))


def change_levels(dx, dy, k, unchanged):
    """|mean distance to the neighbours found in the other image - mean distance to the own ones| in both images."""
    lib = np.flatnonzero(unchanged)
    m = min(int(k.max()) + 1, len(lib))
    ix, iy = (smallest(d, m, lib)[0] for d in (dx, dy))
    use = (np.arange(1, m)[None] < np.minimum(k, m)[:, None]).astype(np.float32)          # neighbours 2 ... k; the first one is the superpixel itself
    mean = lambda d, i: (np.take_along_axis(d, i[:, 1:], 1) * use).sum(1) / np.maximum(use.sum(1), 1)
    return np.abs(mean(dx, ix) - mean(dx, iy)).astype(np.float64), np.abs(mean(dy, iy) - mean(dy, ix)).astype(np.float64)


def run(pair, cfg: Config = Config()) -> dict:
    x, y = inputs(pair, cfg)
    o = Objects(slic(stack_pair(x, y), cfg.superpixels, cfg.compactness))
    fx, fy = (statistics(o, z).reshape(-1, o.n) for z in (x, y))
    dx, dy = sqdist(fx, fx), sqdist(fy, fy)
    kmax = int(round(np.sqrt(o.n)))
    k = degrees(dx, dy, kmax, int(round(kmax / 10)))
    edges, dist = neighbours(o)
    sim = edge_similarity(fx, fy, edges, dist)
    changed = np.zeros(o.n, bool)
    for _ in range(cfg.iterations):
        levels = [without_outliers(f) for f in change_levels(dx, dy, k, ~changed)]
        changed = segmentation(levels, sim, edges, cfg.balance)
        if changed.mean() > 0.95:                                                          # too few unchanged superpixels
            break
    di = sum(o.paint(f / np.average(f, weights=o.size)) for f in levels)
    return dict(change_map=o.paint(changed), difference=di)
