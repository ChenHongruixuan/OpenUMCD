"""AMD-RF: image regression with an affinity matrix prior (Luppino et al., IEEE TGRS 57, 2019).

The pixels whose patches have the most similar affinity matrices in both images are taken as unchanged. They train a random forest that
predicts each image from the other one, and the prediction errors, smoothed by a conditional random field, form the difference map. Implemented from the paper."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core import crf
from ..core.regression import compare
from ..core.threshold import finish
from ..parallel import THREADS

INFO = dict(name='AMD-RF', venue='IEEE TGRS 2019', doi='10.1109/TGRS.2019.2930348', idea='random forest regression between the images, trained on an affinity matrix prior',
            code='https://github.com/llu025/Heterogeneous_CD/tree/master/legacy/Image_Regression')


@dataclass
class Config:
    patch: int = 20                    # k: side of the patches of the prior
    step: int = 5                      # distance between the patches
    trees: int = 64                    # T: trees of the random forest
    features: float = 1 / 3            # r: share of the bands that is considered at every node
    leaf: int = 1                      # S: smallest number of training pixels in a leaf
    share: float = 0.08                # M: training pixels, relative to all pixels
    working: float = 1.3e6             # number of pixels at which the method works; larger images are reduced
    seed: int = 0                      # of the random numbers


def run(pair, cfg: Config = Config()) -> dict:
    from sklearn.ensemble import RandomForestRegressor

    def predict(u, v, idx):
        f, t = u.reshape(-1, u.shape[2]), v.reshape(-1, v.shape[2]).squeeze()
        m = RandomForestRegressor(cfg.trees, max_features=cfg.features, min_samples_leaf=cfg.leaf, n_jobs=THREADS, random_state=cfg.seed).fit(f[idx], t[idx])
        return np.concatenate([m.predict(f[i:i + 400000]).reshape(-1, v.shape[2]) for i in range(0, len(f), 400000)]).reshape(v.shape)
    d, x, y = compare(pair, cfg, predict)
    return finish(crf.smooth(d, (x, y)), pair.shape)
