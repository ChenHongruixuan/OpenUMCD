"""AMD-RF: image regression with an affinity matrix prior (Luppino et al., IEEE TGRS 57, 2019).

Patches whose affinity matrices agree in both images are taken as unchanged. They train a random forest that predicts each image from the
other one, and the prediction errors form the difference map. Implemented from the paper."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.affinity import affinity_distance
from ..core.images import enlarge, prepare, reduction, shrink
from ..core.matching import WORKERS
from ..core.threshold import binarise, otsu

INFO = dict(name='AMD-RF', venue='IEEE TGRS 2019', doi='10.1109/TGRS.2019.2930348', idea='random forest regression between the images, trained on an affinity matrix prior',
            code='https://github.com/llu025/Heterogeneous_CD/tree/master/legacy/Image_Regression')


@dataclass
class Config:
    patch: int = 20                    # side of the patches of the prior
    step: int = 5                      # distance between the patches
    trees: int = 64                    # trees of the random forest
    samples: int = 20000               # training pixels
    radius: int = 0                    # 1: the 3 x 3 neighbourhood of a pixel is used as well
    smooth: float = 3.0                # standard deviation of the Gaussian filter over the errors
    working: float = 1.3e6             # number of pixels at which the method works; larger images are reduced
    classes: int = 2                   # Otsu classes, see core/threshold.py
    close: float = 0.0                 # diameter of the disc of the closing; 1: the side of a square with 1/1500 of the image
    open: float = 0.0                  # the same for the opening by reconstruction
    seed: int = 0                      # of the random numbers


def neighbourhood(x, r=1):
    """Every pixel with the pixels around it as further features; r = 0: the pixel only."""
    if r == 0:
        return x.reshape(-1, x.shape[2])
    p = np.pad(x, ((r, r), (r, r), (0, 0)), 'reflect')
    H, W = x.shape[:2]
    return np.concatenate([p[r + a:r + a + H, r + b:r + b + W] for a in range(-r, r + 1) for b in range(-r, r + 1)], 2).reshape(H * W, -1)


def regress(x, y, train, trees, samples, r, seed):
    """train: flat indices of pixels that count as unchanged. Returns y predicted from x, and x predicted from y."""
    from sklearn.ensemble import RandomForestRegressor
    rng = np.random.default_rng(seed)
    idx = rng.choice(train, min(samples, len(train)), replace=False)
    out = []
    for u, v in ((x, y), (y, x)):
        f, t = neighbourhood(u, r), v.reshape(-1, v.shape[2]).squeeze()
        m = RandomForestRegressor(trees, min_samples_leaf=5, n_jobs=WORKERS, random_state=seed).fit(f[idx], t[idx])
        out.append(np.concatenate([m.predict(f[i:i + 400000]).reshape(-1, v.shape[2]) for i in range(0, len(f), 400000)]).reshape(v.shape))
    return out


def prediction_error(x, y, yhat, xhat, clip=4.0):
    d = 0
    for u, v in ((x, xhat), (y, yhat)):
        e = np.sqrt(((u - v) ** 2).sum(2))
        e = np.minimum(e, e.mean() + clip * e.std())
        d = d + e / e.max()
    return d / 2


def run(pair, cfg: Config = Config()) -> dict:
    import cv2
    s = reduction(pair.shape, cfg.working)
    x, y = shrink(prepare(pair.t1, pair.type_t1), s), shrink(prepare(pair.t2, pair.type_t2), s)
    prior = affinity_distance(x, y, cfg.patch, cfg.step)
    di = prediction_error(x, y, *regress(x, y, np.flatnonzero(prior.ravel() <= otsu(prior)), cfg.trees, cfg.samples, cfg.radius, cfg.seed)).astype(np.float32)
    if cfg.smooth > 0:
        di = cv2.GaussianBlur(di, (0, 0), cfg.smooth)
    di = enlarge(di, pair.shape)
    return dict(change_map=binarise(di, np.sqrt(di.size / 1500), cfg), difference=di)
