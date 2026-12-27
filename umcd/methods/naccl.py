"""NACCL: neighbourhood adaptive class conditional likelihood (Mignotte, AI, Computer Science and Robotics Technology, 2022).

For every pixel, the places that look like its surroundings in the first image show which grey levels to expect in the second one. A pixel that
does not fit the normal distribution of these grey levels has changed. A Markov random field makes the map smooth. The result says which
places are safe to learn from, and everything is done once more with these. Of identical places, at most 5 * knn are used.

Python version of the C++ code by Max Mignotte (http://www-labs.iro.umontreal.ca/~mignotte/). For its licence see THIRD_PARTY.md; the author
asks not to use it for commercial purposes without consent."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.images import enlarge
from ..core.markov import fitted, grey8, iterated_modes, match_histogram, without_small_regions
from ..core.matching import WORKERS

INFO = dict(name='NACCL', venue='ACRT 2022', doi='10.5772/acrt.02',
            idea='similar places in one image predict the grey level in the other', code='http://www-labs.iro.umontreal.ca/~mignotte/ResearchMaterial/index.html#NACCL')


@dataclass
class Config:
    window: int = 5                    # side of the surroundings that are compared
    knn: int = 20                      # similar places
    eps: float = 10.0                  # tolerance of the approximate search
    potts: float = 1.0                 # weight of the neighbourhood in the segmentation
    rounds: int = 2                    # 2: a second round without the places that have changed
    min_region: int = 0                # smaller regions (pixels) are given to the surrounding class
    swap: bool = False                 # True: predict the first image from the second one
    side: int = 450                    # images are reduced by the whole number of times that this fits into their longer side; 0: never
    bands: tuple | None = None         # ((bands of the first image), (bands of the second one)); None: the mean of all


def few_of_each(q, most):
    """Mask of the rows of q to keep, so that no row occurs more than `most` times; the kept ones are evenly spaced."""
    same = np.ascontiguousarray(np.rint(q).astype(np.uint8)).view(f'V{q.shape[1]}').ravel()
    _, group, count = np.unique(same, return_inverse=True, return_counts=True)
    group = group.ravel()
    rank = np.empty(len(q), np.int64)
    rank[np.argsort(group, kind='stable')] = np.arange(len(q)) - np.repeat(np.cumsum(count) - count, count)
    n = count[group]
    return (n <= most) | (rank * most // n != (rank - 1) * most // n)


def expected(a, b, changed, cfg):
    """Mean and variance of the grey levels of b at the places that look like the surroundings of each pixel in a, in any orientation."""
    from scipy.ndimage import maximum_filter
    from scipy.spatial import cKDTree
    w, h, n = cfg.window, cfg.window // 2, a.size
    q = np.lib.stride_tricks.sliding_window_view(np.pad(a, h, mode='wrap'), (w, w)).reshape(n, w, w)
    safe = np.flatnonzero(~maximum_filter(changed, w, mode='wrap').ravel())
    safe = safe if len(safe) > 10 * cfg.knn else np.arange(n)
    safe = safe[few_of_each(q[safe].reshape(len(safe), -1), 5 * cfg.knn)]
    tree = cKDTree(q[safe].reshape(len(safe), -1), balanced_tree=False, compact_nodes=False)
    turned = lambda m: np.rot90(q, m % 4, (1, 2))[..., ::-1 if m > 3 else 1].reshape(n, -1)
    d, k = zip(*(tree.query(turned(m), cfg.knn, eps=cfg.eps, workers=WORKERS) for m in range(8)))
    d, k = np.concatenate(d, 1), np.concatenate(k, 1)
    best = np.argpartition(d, cfg.knn - 2, 1)[:, :cfg.knn - 1]
    v = b.ravel()[safe][np.take_along_axis(k, best, 1)].astype(np.float64)
    m = v.mean(1) + 0.5
    s2 = ((v - m[:, None]) ** 2).sum(1) / (v.shape[1] - 1) + 0.5
    return np.floor(m).reshape(a.shape), np.floor(s2).reshape(a.shape)


def middle(x):
    """3 x 3 median filter (the first of the larger half), without the border."""
    from scipy.ndimage import rank_filter
    out = x.copy()
    out[1:-1, 1:-1] = rank_filter(x, 5, 3)[1:-1, 1:-1]
    return out


def run(pair, cfg: Config = Config()) -> dict:
    a, b = (grey8(x) for x in fitted(pair, cfg.side, cfg.bands))
    if cfg.swap:
        a, b = b, a
    a = match_histogram(a, b)
    b = match_histogram(b, a)
    cm = np.zeros(a.shape, bool)
    uniform = np.log(max(float(b.max() - b.min()), 1.0))
    for _ in range(cfg.rounds):
        m, s2 = expected(a, b, cm, cfg)
        m = middle(m)
        fit = np.where(s2 > 0, 0.5 * np.log(2 * np.pi * np.maximum(s2, 1)) + (b - m) ** 2 / (2 * np.maximum(s2, 1)), -1e6)
        cost = np.stack([fit, np.full(a.shape, uniform)], 2).astype(np.float32)
        lab = iterated_modes(cost, (cost[..., 1] < cost[..., 0]).astype(np.int64), cfg.potts, 39, True)
        cm = lab > 0
    cm = without_small_regions(cm, cfg.min_region)
    di = np.log1p(np.maximum((b - m) ** 2 / np.maximum(s2, 1), 0))
    return dict(change_map=enlarge(cm, pair.shape, nearest=True) > 0, difference=enlarge(di, pair.shape))
