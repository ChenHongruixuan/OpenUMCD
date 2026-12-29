"""Change detection by regression: pixels that are probably unchanged train a model that predicts each image from the other one.

The training pixels and the difference map follow Luppino et al. (IEEE TGRS 57, 2019)."""
from __future__ import annotations

import numpy as np

from .affinity import affinity_distance
from .images import prepare, reduction, shrink


def prediction_error(x, y, yhat, xhat, clip=4.0):
    d = 0
    for u, v in ((x, xhat), (y, yhat)):
        e = np.sqrt(((u - v) ** 2).sum(2))
        e = np.minimum(e, e.mean() + clip * e.std())
        d = d + e / max(e.max(), 1e-12)
    return d / 2


def compare(pair, cfg, predict):
    """Difference map, with values from 0 to 1, and the two images from which it was computed, reduced to about cfg.working pixels.

    predict(u, v, idx): image v predicted from image u, with a model trained on the pixels idx (flat indices), those whose surroundings differ least
    between the images. Fields of cfg: patch, step, share, working, seed."""
    s = reduction(pair.shape, cfg.working)
    x, y = shrink(prepare(pair.t1, pair.type_t1), s), shrink(prepare(pair.t2, pair.type_t2), s)
    prior = affinity_distance(x, y, cfg.patch, cfg.step).ravel()
    order = np.random.default_rng(cfg.seed).permutation(prior.size)                        # equal pixels in random order
    idx = order[np.argsort(prior[order], kind='stable')[:max(int(cfg.share * prior.size), 1)]]
    return prediction_error(x, y, predict(x, y, idx), predict(y, x, idx)).astype(np.float32), x, y
