"""From a difference map to a change map: automatic thresholds, clustering and the morphological filter."""
from __future__ import annotations

import numpy as np

from .images import enlarge


def otsu(data: np.ndarray, num: int = 1000, weights: np.ndarray | None = None) -> float:
    """Otsu threshold on `num` equally spaced candidates. weights: for example the number of pixels of every object."""
    x = np.asarray(data, np.float64).ravel()
    w = np.ones_like(x) if weights is None else np.asarray(weights, np.float64).ravel()
    lo, hi = x.min(), x.max()
    if hi <= lo:
        return float(lo)
    step = (hi - lo) / num
    # value k = lo + (k + 1) * step; class 1 is x < value
    k = np.clip(np.floor((x - lo) / step).astype(np.int64), 0, num)
    cnt = np.bincount(k, weights=w, minlength=num + 1)
    tot = np.bincount(k, weights=w * x, minlength=num + 1)
    c1, s1 = np.cumsum(cnt)[:num], np.cumsum(tot)[:num]
    n, s = cnt.sum(), tot.sum()
    c2, s2 = n - c1, s - s1
    with np.errstate(divide='ignore', invalid='ignore'):
        var = c1 * c2 / (n * n) * (s1 / c1 - s2 / c2) ** 2
    var[~np.isfinite(var)] = -1.0
    return float(lo + (int(np.argmax(var)) + 1) * step)


def otsu_top(data: np.ndarray, bins: int = 256, weights: np.ndarray | None = None) -> float:
    """Upper threshold of a three-class Otsu segmentation (unchanged / uncertain / changed), by exhaustive search on a histogram."""
    x = np.asarray(data, np.float64).ravel()
    lo, hi = x.min(), x.max()
    if hi <= lo:
        return float(lo)
    h, e = np.histogram(x, bins, (lo, hi), weights=weights)
    p = h / h.sum()
    w = np.concatenate([[0], np.cumsum(p)])
    m = np.concatenate([[0], np.cumsum(p * (e[:-1] + e[1:]) / 2)])
    # contribution of the class that covers bins i..j-1 to the between-class variance
    dw, dm = w[None, :] - w[:, None], m[None, :] - m[:, None]
    with np.errstate(divide='ignore', invalid='ignore'):
        s = np.where(dw > 1e-12, dm ** 2 / dw, 0.0)
    total = s[0, :, None] + s + s[:, bins][None, :]          # total[i, j]: thresholds after bin i and bin j
    i, j = np.triu_indices(bins + 1, 1)
    ok = (i > 0) & (j < bins)
    k = np.argmax(total[i[ok], j[ok]])
    return float(e[j[ok][k]])


def shoulder(data: np.ndarray, t: float, bins: int = 64) -> float:
    """Shape of the density above the threshold t: its highest value beyond the middle between t and the mean of the values above t, divided by
    its value at t. An exponential tail gives exp(-1/2) = 0.61, a second mode more than 1. Values equal to the maximum are left out."""
    from scipy.ndimage import gaussian_filter1d
    x = np.asarray(data, np.float64).ravel()
    m = x < x.max()
    h, e = np.histogram(x[m], bins, (x.min(), x.max()))
    h, c = gaussian_filter1d(h.astype(float), 1.5), (e[:-1] + e[1:]) / 2
    m &= x > t
    if not m.any():
        return 0.0
    half = (t + x[m].mean()) / 2
    return float(max(np.interp(half, c, h), h[c >= half].max(initial=0)) / max(np.interp(t, c, h), 1e-9))


def otsu_auto(data: np.ndarray, flat: float = 0.8) -> float:
    """Otsu threshold of two classes if shoulder() is at least `flat`, otherwise the upper threshold of three classes."""
    t = otsu(data)
    return t if shoulder(data, t) >= flat else otsu_top(data)


def morphology(cm: np.ndarray, close: float, open_: float) -> np.ndarray:
    """Closing, then opening by reconstruction with discs of the given diameters: every region in which the disc fits keeps its whole shape."""
    import cv2
    x = np.asarray(cm, np.uint8)
    disc = lambda s: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (s, s))
    close, open_ = int(round(close)), int(round(open_))
    if close > 1:
        x = cv2.morphologyEx(x, cv2.MORPH_CLOSE, disc(close))
    if open_ > 1:
        n, lab = cv2.connectedComponents(x, connectivity=8)
        keep = np.zeros(n, bool)
        keep[lab[cv2.morphologyEx(x, cv2.MORPH_OPEN, disc(open_)) > 0]] = True
        keep[0] = False
        x = keep[lab]
    return np.asarray(x, bool)


def binarise(di: np.ndarray, size: float, cfg) -> np.ndarray:
    """The change map: Otsu threshold and morphological filter.

    size: diameter of a median object in pixels. cfg: a Config with classes, close and open."""
    t = {0: otsu_auto, 2: otsu, 3: otsu_top}[cfg.classes](di)
    return morphology(di > t, cfg.close * size, cfg.open * size)


def pca_kmeans(di: np.ndarray, side: int) -> np.ndarray:
    """PCA and k-means (Celik, IEEE GRSL 6, 2009): every pixel is described by the first `side` principal components of the side x side pixels around it,
    and the pixels are divided into two clusters. Returns the cluster with the larger values (H, W); nothing if all pixels are alike."""
    import cv2
    x, (H, W) = di.astype(np.float64), (n // side for n in di.shape)
    blocks = x[:H * side, :W * side].reshape(H, side, W, side).swapaxes(1, 2).reshape(H * W, -1)
    axes = np.linalg.eigh(np.cov(blocks.T))[1][:, :-side - 1:-1]
    f = np.stack([cv2.filter2D(x, -1, a.reshape(side, side), borderType=cv2.BORDER_REPLICATE) for a in axes.T], 2)
    upper = x > otsu(x)
    for _ in range(100):
        if upper.all() or not upper.any():
            break
        a, b = f[upper].mean(0), f[~upper].mean(0)
        new = f @ (a - b) > (a @ a - b @ b) / 2                                # nearer to a than to b
        if (new == upper).all():
            break
        upper = new
    if upper.all() or not upper.any():
        return np.zeros(x.shape, bool)
    return upper if x[upper].mean() > x[~upper].mean() else ~upper


def finish(di: np.ndarray, shape, threshold=otsu) -> dict:
    """The result of a method: the difference map in the size of the images, and as change map its values above threshold(di)."""
    di = enlarge(di, shape)
    return dict(change_map=di > threshold(di), difference=di)
