"""SDA-HCD: spectral domain analysis (Sun et al., Graph signal processing for heterogeneous change detection, IEEE TGRS 60, 2022).

The structure of one image is a graph of similar superpixels, and the other image is a signal on this graph. Changes bring frequencies into the
signal that the graph does not have. The signal is split into a smooth part, which is the first image translated into the domain of the second one,
and a part that is zero for most superpixels, the change. `backward` exchanges the roles of the two images.

Python version of the MATLAB code by Yuli Sun, Copyright (c) 2022 (https://github.com/yulisun/HCD-GSP), MIT licence, see THIRD_PARTY.md."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.segment import Objects, slic, stack_pair
from ..core.superpixels import adaptive_graph, inputs, laplacian, segment_vectors, shrink_columns, solve, sqdist, statistics

INFO = dict(name='SDA-HCD', venue='IEEE TGRS 2022', doi='10.1109/TGRS.2022.3221489', idea='image regression with high-pass filters on a superpixel graph',
            code='https://github.com/yulisun/HCD-GSP')


@dataclass
class Config:
    backward: bool = False             # False: structure of the first image; True: of the second one
    superpixels: int = 5000            # number of superpixels
    filter: tuple = (1.0, 1.0, 1.0)    # weights of the Laplacian of the graph, its square, its cube, ... in the filter
    iterations: int = 10               # of the regression
    lam: float = 0.05                  # weight of the sparsity; the larger, the fewer changes
    mu: float = 0.4                    # penalty parameter of the alternating direction method of multipliers (ADMM)
    balance: float = 0.05              # weight of the data in the segmentation; the smaller, the smoother the map
    compactness: float = 0.3           # compactness of the superpixels
    log: bool = True                   # logarithm of SAR images
    bands: tuple | None = None         # ((bands of the first image), (bands of the second one)); None: all
    clip: float = 0.0                  # percent of the pixels of every band that are cut at both ends


class Polynomial:
    """w_1 L + w_2 L^2 + ..., for solve(): applied step by step, never written out."""

    def __init__(self, lap, weights):
        self.lap, self.weights = lap, weights

    def __matmul__(self, z):
        out = 0
        for w in self.weights[::-1]:
            out = self.lap @ (w * z + out)
        return out

    def diagonal(self):
        return sum(w * self.lap.diagonal() ** (m + 1) for m, w in enumerate(self.weights))   # only scales the steps of the solver


def regress(y, high, cfg):
    """The part of the signal y (D, N) that does not fit to the graph. high: the high-pass filter."""
    z, delta, dual = y, np.zeros_like(y), np.zeros_like(y)
    for it in range(cfg.iterations):
        old = delta
        z = solve(cfg.mu, 2, high, cfg.mu * (y + delta) - dual, z)
        delta = shrink_columns(z - y + dual / cfg.mu, cfg.lam / cfg.mu)
        dual = dual + cfg.mu * (z - y - delta)
        if it > 2 and np.linalg.norm(delta - old) < 1e-2 * np.linalg.norm(delta):
            break
    return delta


def run(pair, cfg: Config = Config()) -> dict:
    x, y = inputs(pair, cfg)
    o = Objects(slic(stack_pair(x, y), cfg.superpixels, cfg.compactness))
    if cfg.backward:
        x, y = y, x
    fx, fy = (statistics(o, z)[[0, 2]].reshape(-1, o.n) for z in (x, y))                   # mean and median
    lap = laplacian(adaptive_graph(np.sqrt(sqdist(fx, fx)))).tocsr()
    return segment_vectors(o, regress(fy, Polynomial(lap, cfg.filter), cfg), cfg.balance)
