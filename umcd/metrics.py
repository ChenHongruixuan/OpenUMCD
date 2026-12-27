"""Accuracy of a change map: overall accuracy (OA, percent), F1 score and Kappa coefficient (KC) of the class 'changed'."""
from __future__ import annotations

import numpy as np


def evaluate(change_map: np.ndarray, pair) -> dict:
    """Scores of a change map against the reference pair.gt, on the pixels pair.valid."""
    if pair.gt is None:
        raise ValueError('this pair has no reference map (gt)')
    use = np.ones(pair.shape, bool) if pair.valid is None else pair.valid
    cm, gt = np.asarray(change_map)[use] > 0, pair.gt[use]
    n = float(gt.size)
    tp, fp, fn = (float(np.count_nonzero(m)) for m in (cm & gt, cm & ~gt, ~cm & gt))
    tn = n - tp - fp - fn
    oa = (tp + tn) / n
    pe = ((tp + fn) * (tp + fp) + (tn + fp) * (tn + fn)) / (n * n)
    return dict(OA=100 * oa, F1=2 * tp / max(2 * tp + fp + fn, 1), KC=(oa - pe) / (1 - pe) if pe < 1 else 0.0,
                precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1))


def auc(difference: np.ndarray, pair) -> float:
    """Area under the ROC curve of a difference map."""
    from scipy.stats import rankdata
    use = np.ones(pair.shape, bool) if pair.valid is None else pair.valid
    d, gt = np.asarray(difference)[use], pair.gt[use]
    p, n = gt.sum(), (~gt).sum()
    return float((rankdata(d)[gt].sum() - p * (p + 1) / 2) / (p * n))
