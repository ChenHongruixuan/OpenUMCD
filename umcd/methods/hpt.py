"""HPT: homogeneous pixel transformation (Liu et al., IEEE TIP 27, 2018).

The value that a pixel would have in the other image is the weighted mean of the values of those unchanged pixels that look most like it. Both images
are translated in this way, and the differences to the real images are added up. Fuzzy c-means divides them into two clusters, and a filter that takes
the neighbours of a pixel as evidence removes small errors. The unchanged pixels come from the affinity matrix prior of Luppino et al. (IEEE TGRS 57,
2019), so no training data is needed. Implemented from the papers."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.images import enlarge
from ..core.regression import compare
from ..parallel import THREADS

INFO = dict(name='HPT', venue='IEEE TIP 2018', doi='10.1109/TIP.2017.2784560', idea='nearest-neighbour regression between the images, trained on an affinity matrix prior',
            code='')


@dataclass
class Config:
    neighbours: int = 50               # K: number of similar unchanged pixels
    gamma: float = 100.0               # the larger, the more the most similar ones count
    patch: int = 20                    # side of the patches of the prior
    step: int = 5                      # distance between the patches
    share: float = 0.08                # training pixels, relative to all pixels
    window: int = 5                    # side of the window of the filter
    trust: float = 0.9                 # how much the neighbours count as evidence, from 0 to 1
    working: float = 3e5               # number of pixels at which the method works; larger images are reduced
    seed: int = 0                      # of the random numbers


def memberships(d, bins=2048):
    """Fuzzy c-means with two clusters and the exponent 2: membership of every value in the cluster with the larger values."""
    h, e = np.histogram(d, bins)
    v, c = (e[1:] + e[:-1]) / 2, np.array([d.mean() - d.std(), d.mean() + 2 * d.std()])
    upper = lambda z: (z - c[0]) ** 2 / np.maximum((z - c[0]) ** 2 + (z - c[1]) ** 2, 1e-12)
    for _ in range(200):
        u = upper(v)
        new = np.array([(w * h * v).sum() / max((w * h).sum(), 1e-12) for w in ((1 - u) ** 2, u ** 2)])
        done, c = np.abs(new - c).max() < 1e-6, new
        if done:
            break
    return upper(d)


def fused(u, window, trust):
    """Dempster's rule: every pixel in the window gives evidence for its own cluster, as far as it is trusted. True: more evidence for the upper cluster."""
    import cv2
    s = np.log(trust * u + 1 - trust) - np.log(trust * (1 - u) + 1 - trust)
    return cv2.blur(s, (window, window)) > 0


def run(pair, cfg: Config = Config()) -> dict:
    from scipy.spatial import cKDTree

    def predict(u, v, idx):
        f, t = u.reshape(-1, u.shape[2]), v.reshape(-1, v.shape[2])
        values, where = np.unique(f, axis=0, return_inverse=True)                          # equal pixels are predicted once
        d, i = cKDTree(f[idx]).query(values, min(cfg.neighbours, len(idx)), workers=THREADS)
        w = np.maximum(np.exp(-cfg.gamma * d / np.maximum(d[:, -1:], 1e-12)), 1e-300)      # relative to the farthest of the K pixels
        out = np.empty((len(values), t.shape[1]), np.float32)
        for a in range(0, len(values), 50000):                                             # in blocks
            b = slice(a, a + 50000)
            out[b] = (w[b, :, None] * t[idx][i[b]]).sum(1) / w[b].sum(1, keepdims=True)
        return out[where.ravel()].reshape(v.shape)
    d, _, _ = compare(pair, cfg, predict)
    cm = fused(memberships(d), cfg.window, cfg.trust)
    return dict(change_map=enlarge(cm, pair.shape, nearest=True) > 0, difference=enlarge(d, pair.shape))
