"""SRF: structural regression fusion (Sun et al., IEEE TGRS 61, 2023).

Each image is translated into the domain of the other one with a graph that keeps its structure. The two translations help each other: a
superpixel that has changed in one direction is likely to have changed in the other one, and similar superpixels change together.

Python version of the MATLAB code by Yuli Sun, Copyright (c) 2022 (https://github.com/yulisun/SRF), MIT licence, see THIRD_PARTY.md."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.segment import Objects, slic, stack_pair
from ..core.superpixels import adaptive_graph, edge_similarity, inputs, laplacian, neighbours, segmentation, shrink_columns, solve, sqdist, statistics

INFO = dict(name='SRF', venue='IEEE TGRS 2023', doi='10.1109/TGRS.2023.3294884', idea='image regression in both directions, fused',
            code='https://github.com/yulisun/SRF')


@dataclass
class Config:
    superpixels: int = 5000            # number of superpixels
    iterations: int = 10               # of the regression
    lam: float = 0.1                   # weight of the sparsity; the larger, the fewer changes
    beta: float = 1.0                  # weight of the smoothness of the change on the graph that both images share
    eta: float = 0.5                   # how much the two directions support each other
    mu: float = 0.4                    # penalty parameter of the alternating direction method of multipliers (ADMM)
    gradual: bool = True               # True: gradient steps towards the new difference; False: the solution in one step
    smooth: int = 5                    # side of the mean filter that is applied to the images first
    balance: float = 0.05              # weight of the data in the segmentation; the smaller, the smoother the map
    compactness: float = 0.3           # compactness of the superpixels
    log: bool = True                   # logarithm of SAR images
    bands: tuple | None = None         # ((bands of the first image), (bands of the second one)); None: all
    clip: float = 0.0                  # percent of the pixels of every band that are cut at both ends


def difference(q, own, other, cfg):
    """New change vectors: close to q, sparse, and longer where the other direction shows a change."""
    length = lambda d: np.sqrt((d ** 2).sum(0))
    u, support = 2 * cfg.mu, length(other)
    if not cfg.gradual:
        return shrink_columns(q, (cfg.lam - cfg.eta * support + cfg.eta * support.max() / 8) / u)
    for _ in range(100):
        own = own - 0.01 * ((cfg.lam - cfg.eta * support) / (length(own) + 1e-12) * own + u * (own - q))
    return own


def regress(fx, fy, lx, ly, lf, cfg):
    """Change vectors in the domain of the second and of the first image. lx, ly, lf: Laplacians of the two graphs and of the common one."""
    mu = cfg.mu
    sides = [dict(target=t, lap=l, z=t.copy(), delta=np.zeros_like(t), p=np.zeros_like(t), w=np.zeros_like(t), v=np.zeros_like(t)) for t, l in ((fy, lx), (fx, ly))]
    for it in range(cfg.iterations):
        old = [s['delta'] for s in sides]
        for s, o in (sides, sides[::-1]):
            s['z'] = solve(mu, 4, s['lap'], mu * (s['target'] + s['delta']) - s['w'], s['z'])
            s['delta'] = difference((mu * (s['z'] - s['target'] + s['p']) + s['w'] - s['v']) / (2 * mu), s['delta'], o['delta'], cfg)
            s['p'] = solve(mu, 4 * cfg.beta, lf, mu * s['delta'] + s['v'], s['p'])
            s['w'] = s['w'] + mu * (s['z'] - s['target'] - s['delta'])
            s['v'] = s['v'] + mu * (s['delta'] - s['p'])
        if it > 2 and sum(np.linalg.norm(s['delta'] - d) / max(np.linalg.norm(s['delta']), 1e-12) for s, d in zip(sides, old)) < 1e-2:
            break
    return [s['delta'] for s in sides]


def run(pair, cfg: Config = Config()) -> dict:
    import cv2
    x, y = (cv2.blur(z, (cfg.smooth, cfg.smooth), borderType=cv2.BORDER_REFLECT).reshape(z.shape) for z in inputs(pair, cfg))
    o = Objects(slic(stack_pair(x, y), cfg.superpixels, cfg.compactness))
    fx, fy = (statistics(o, z)[[0, 2]].reshape(-1, o.n) for z in (x, y))                   # mean and median
    graphs = [adaptive_graph(np.sqrt(sqdist(f, f))) for f in (fx, fy)]
    for g in graphs:
        g.setdiag(0)
    lx, ly, lf = (laplacian(g).tocsr() for g in (*graphs, graphs[0].minimum(graphs[1])))
    levels = [np.sqrt((d ** 2).sum(0)) for d in regress(fx, fy, lx, ly, lf, cfg)]
    edges, dist = neighbours(o)
    changed = segmentation(levels, edge_similarity(fx, fy, edges, dist), edges, cfg.balance)
    return dict(change_map=o.paint(changed), difference=o.paint(sum(f / max(np.average(f, weights=o.size), 1e-12) for f in levels)))
