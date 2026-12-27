"""SCASC: sparse-constrained adaptive structure consistency (Sun et al., IEEE TGRS 60, 2022).

A graph links every superpixel of one image to the superpixels that look like it. The other image is replaced by the image that has the same
structure and is close to it, up to a difference that is zero for most superpixels. That difference is the change.

Python version of the MATLAB code by Yuli Sun, Copyright (c) 2021 (https://github.com/yulisun/SCASC), MIT licence, see THIRD_PARTY.md."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.segment import Objects, slic, stack_pair
from ..core.superpixels import adaptive_graph, inputs, laplacian, segment_vectors, shrink_columns, solve, sqdist, statistics

INFO = dict(name='SCASC', venue='IEEE TGRS 2022', doi='10.1109/TGRS.2021.3110998', idea='sparse image regression on one adaptive graph',
            code='https://github.com/yulisun/SCASC')


@dataclass
class Config:
    backward: bool = False             # False: structure of the first image; True: of the second one
    both: bool = False                 # superpixels follow False: the image that gives the structure; True: both images
    superpixels: int = 5000            # number of superpixels
    iterations: int = 10               # of the regression
    lam: float = 0.1                   # weight of the sparsity; the larger, the fewer changes
    mu: float = 0.4                    # penalty parameter of the alternating direction method of multipliers (ADMM)
    balance: float = 0.05              # weight of the data in the segmentation; the smaller, the smoother the map
    compactness: float = 0.3           # compactness of the superpixels
    log: bool = True                   # logarithm of SAR images
    bands: tuple | None = None         # ((bands of the first image), (bands of the second one)); None: all
    clip: float = 0.0                  # percent of the pixels of every band that are cut at both ends


def regress(y, lap, cfg):
    """The sparse difference between y, features (D, N), and the image with the structure of the graph."""
    z, delta, dual = y.copy(), np.zeros_like(y), np.zeros_like(y)
    for it in range(cfg.iterations):
        old = delta
        z = solve(cfg.mu, 4, lap, cfg.mu * (y + delta) - dual, z)
        delta = shrink_columns(z - y + dual / cfg.mu, cfg.lam / cfg.mu)
        dual = dual + cfg.mu * (z - y - delta)
        if it > 2 and np.linalg.norm(delta - old) < 1e-2 * np.linalg.norm(delta):
            break
    return delta


def run(pair, cfg: Config = Config()) -> dict:
    x, y = inputs(pair, cfg)
    if cfg.backward:
        x, y = y, x
    layers = stack_pair(x, y)
    o = Objects(slic(layers if cfg.both else layers[..., :x.shape[2]], cfg.superpixels, cfg.compactness))
    fx, fy = (statistics(o, z).reshape(-1, o.n) for z in (x, y))
    graph = adaptive_graph(np.sqrt(sqdist(fx, fx)))
    return segment_vectors(o, regress(fy, laplacian(graph).tocsr(), cfg), cfg.balance)
