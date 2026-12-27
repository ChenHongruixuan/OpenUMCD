"""VDF-HCD: vertex domain filtering (Sun et al., Graph signal processing for heterogeneous change detection, IEEE TGRS 60, 2022).

The structure of an image is a graph of similar superpixels, and the image is a signal on this graph. A low-pass filter that is built on the
graph of one image leaves the other image as it is where both have the same structure. Its polynomial reaches neighbours of neighbours.

Python version of the MATLAB code by Yuli Sun, Copyright (c) 2022 (https://github.com/yulisun/HCD-GSP), MIT licence, see THIRD_PARTY.md."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.segment import Objects, slic, stack_pair
from ..core.superpixels import edge_similarity, inputs, neighbours, segmentation, smallest, sqdist, statistics, without_outliers
from ..core.threshold import otsu

INFO = dict(name='VDF-HCD', venue='IEEE TGRS 2022', doi='10.1109/TGRS.2022.3221489', idea='polynomial filters on superpixel graphs',
            code='https://github.com/yulisun/HCD-GSP')


@dataclass
class Config:
    superpixels: int = 5000            # number of superpixels
    cutoff: float = 0.9                # the filter keeps what is smoother than this; 1: constant on the graph
    order: int = 4                     # of the polynomial
    iterations: int = 6                # rounds of filtering and segmentation
    balance: float = 0.05              # weight of the data in the segmentation; the smaller, the smoother the map
    compactness: float = 0.3           # compactness of the superpixels
    log: bool = True                   # logarithm of SAR images
    bands: tuple | None = None         # ((bands of the first image), (bands of the second one)); None: all
    clip: float = 0.0                  # percent of the pixels of every band that are cut at both ends


def walk(d, k, library):
    """Transition matrix of the graph that links every superpixel to its k most similar ones in the library. d: squared distances (N, N)."""
    from scipy.sparse import csr_matrix
    n, k = len(d), min(k + 1, len(library))
    i = smallest(d, k, library)[0]
    w = (i != np.arange(n)[:, None]).astype(np.float64)
    w /= np.maximum(w.sum(1, keepdims=True), 1)
    return csr_matrix((w.ravel(), i.ravel(), np.arange(0, n * k + 1, k)), (n, n))


def spread_of(p, h, f):
    """sum_j G_ij |f_i - f_j|^2 for the filter G = sum_m h_m P^m, m = 1, 2, ... f: features (D, N)."""
    z = np.r_[np.ones((1, f.shape[1])), (f ** 2).sum(0)[None], f].T                          # G is applied to signals, never written out
    out, q = 0, z
    for c in h:
        q = p @ q
        out = out + c * q
    return z[:, 1] * out[:, 0] + out[:, 1] - 2 * (z[:, 2:] * out[:, 2:]).sum(1)


def run(pair, cfg: Config = Config()) -> dict:
    x, y = inputs(pair, cfg)
    o = Objects(slic(stack_pair(x, y), cfg.superpixels, cfg.compactness))
    fx, fy = (statistics(o, z)[[0, 2]].reshape(-1, o.n) for z in (x, y))                   # mean and median
    dx, dy = sqdist(fx, fx), sqdist(fy, fy)
    s = np.linspace(-1, 1, 5000)
    h = np.polyfit(s, (np.sign(s - cfg.cutoff) + 1) / 2, cfg.order)[::-1][1:]                # coefficients of P, P^2, ...
    k = int(round(np.sqrt(o.n)))
    own = [spread_of(walk(d, k, np.arange(o.n)), h, f) for d, f in ((dx, fx), (dy, fy))]
    edges, dist = neighbours(o)
    similarity = edge_similarity(fx, fy, edges, dist)
    changed = np.zeros(o.n, bool)
    for t in range(cfg.iterations):
        library = np.flatnonzero(~changed)
        if len(library) < 0.05 * o.n:                                                      # too few unchanged superpixels
            break
        px, py = walk(dx, k, library), walk(dy, k, library)
        levels = [np.maximum(without_outliers(v), 0) for v in (spread_of(py, h, fx) - own[0], spread_of(px, h, fy) - own[1])]
        if t == 0:
            changed = np.any([f / max(f.max(), 1e-12) > otsu(f / max(f.max(), 1e-12), 256) for f in levels], 0)
        else:
            changed = segmentation(levels, similarity, edges, cfg.balance)
    di = sum(o.paint(f / max(np.average(f, weights=o.size), 1e-12)) for f in levels)
    return dict(change_map=o.paint(changed), difference=di)
