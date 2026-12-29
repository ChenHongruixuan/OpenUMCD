"""CPIT: image translation guided by a change prior (Sun et al., IEEE TIP 2026).

Each image is translated into the domain of the other one so that similar superpixels stay together and dissimilar ones stay apart. A
comparison of the relations in both images tells in advance which pairs of superpixels have probably the same label and which ones do not,
and this prior shapes the changes that are found during the translation.

Python version of the MATLAB code by Yuli Sun, Copyright (c) 2025 (https://github.com/yulisun/CPIT), MIT licence, see THIRD_PARTY.md."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.relations import Springs, relations, translate
from ..core.segment import Objects, slic, stack_pair
from ..core.superpixels import blur, edge_similarity, inputs, neighbours, quartiles, segmentation, sqdist, unit

INFO = dict(name='CPIT', venue='IEEE TIP 2026', doi='10.1109/TIP.2026.3707008', idea='image regression guided by pairwise change priors',
            code='https://github.com/yulisun/CPIT')


@dataclass
class Config:
    superpixels: int = 2500            # N_s: number of superpixels
    beta1: float = 10.0                # weight of the dissimilar superpixels when the second image is translated
    beta2: float = 20.0                # the same for the first image
    together: float = 4.0              # alpha_sc: weight of the pairs that probably have the same label
    apart: float = 0.25                # alpha_si: weight of the pairs that probably have different labels
    lam: float = 0.1                   # weight of the sparsity; the larger, the fewer changes
    mu: float = 0.4                    # penalty parameter of the alternating direction method of multipliers (ADMM)
    outer: int = 20                    # iterations of the regression
    inner: int = 10                    # gradient steps in each iteration
    smooth: int = 5                    # side of the mean filter that is applied to the images first
    balance: float = 0.1               # weight of the data in the segmentation; the smaller, the smoother the map
    disc: int = 3                      # radius of the disc of the closing and the opening of the change map, in pixels
    compactness: float = 0.3           # compactness of the superpixels
    log: bool = True                   # logarithm of SAR images
    bands: tuple | None = None         # ((bands of the first image), (bands of the second one)); None: all
    clip: float = 0.0                  # percent of the pixels of every band that are cut at both ends


def change_prior(dx, dy, x, y):
    """Weights (N, N) of the pairs of superpixels with probably the same label and of those with probably different labels.

    dx, dy: squared distances in the two images; x, y: (similar, dissimilar) in the two images, see relations()."""
    same = apart = 0
    for (s, r), (s2, r2), d in ((x, y, dy), (y, x, dx)):                                    # the relations of one image, looked up in the other one
        near = d <= np.where(s2 > 0, d, 0).max(1, keepdims=True)
        far = d >= np.where((r2 > 0) & (d > 0), d, d.max()).min(1, keepdims=True)
        s, r = s > 0, r > 0
        rows = [(s & near) * np.exp(-d), s & far, r & near]
        rows = [q / np.maximum(q.sum(1, keepdims=True), 1) for q in rows]
        same, apart = same + rows[0], apart + rows[1] + rows[2]
    return same, apart


def clean(cm, radius):
    """Closing and opening of a change map with a disc."""
    import cv2
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    return cv2.morphologyEx(cv2.morphologyEx(cm.astype(np.uint8), cv2.MORPH_CLOSE, disc), cv2.MORPH_OPEN, disc) > 0


def run(pair, cfg: Config = Config()) -> dict:
    x, y = (blur(z, cfg.smooth) for z in inputs(pair, cfg))
    o = Objects(slic(stack_pair(x, y), cfg.superpixels, cfg.compactness))
    fx, fy = (unit(quartiles(o, z)).reshape(-1, o.n) for z in (x, y))
    dx, dy = sqdist(fx, fx), sqdist(fy, fy)
    k = int(round(np.sqrt(o.n)))
    gx, gy = (relations(np.sqrt(d), k, 5 * k) for d in (dx, dy))
    prior = Springs(*change_prior(dx, dy, gx, gy))
    levels = [np.linalg.norm(translate(f, Springs(*g), b, cfg, prior), axis=0) for f, g, b in ((fy, gx, cfg.beta1), (fx, gy, cfg.beta2))]
    edges, dist = neighbours(o)
    changed = segmentation(levels, edge_similarity(fx, fy, edges, dist), edges, cfg.balance)
    return dict(change_map=clean(o.paint(changed), cfg.disc), difference=o.paint(sum(f / max(np.average(f, weights=o.size), 1e-12) for f in levels)))
