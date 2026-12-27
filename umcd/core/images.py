"""Scaling of the input images."""
from __future__ import annotations

import numpy as np


def logarithm(img: np.ndarray, kind: str) -> np.ndarray:
    """float32 image; logarithm of SAR images, with zeros replaced by the smallest positive value."""
    x = np.asarray(img, np.float32)
    if kind == 'sar':
        m = x > 0
        x = np.log(np.where(m, x, x[m].min()) + 1.0)
    return x


def prepare(img: np.ndarray, kind: str, clip: float = 0.5) -> np.ndarray:
    """Logarithm for SAR, clipping at two percentiles, zero mean and unit variance in every band."""
    x = logarithm(img, kind)
    f = x.reshape(-1, x.shape[2])
    lo, hi = np.percentile(f[::max(len(f) // 400000, 1)], [clip, 100 - clip], axis=0)
    x = np.clip(x, lo, np.maximum(hi, lo + 1e-6))
    f = x.reshape(-1, x.shape[2])
    return ((x - f.mean(0, dtype=np.float64)) / np.maximum(f.std(0, dtype=np.float64), 1e-6)).astype(np.float32)


def shrink(img: np.ndarray, s: int) -> np.ndarray:
    """Mean of s x s pixels, for any number of bands."""
    import cv2
    if s == 1:
        return img
    h, w = img.shape[0] // s, img.shape[1] // s
    small = lambda z: cv2.resize(z, (w, h), interpolation=cv2.INTER_AREA)
    if img.ndim == 2:
        return small(img)
    return np.concatenate([small(img[..., b:b + 4]).reshape(h, w, -1) for b in range(0, img.shape[2], 4)], 2)          # OpenCV takes up to 4 bands


def enlarge(d: np.ndarray, shape, nearest: bool = False) -> np.ndarray:
    """A map in the size of the images."""
    import cv2
    how = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    return d if d.shape == tuple(shape) else cv2.resize(d.astype(np.float32), tuple(shape)[::-1], interpolation=how)


def reduction(shape, working: float) -> int:
    """Factor by which an image is reduced so that it has about `working` pixels."""
    return max(int(round(np.sqrt(shape[0] * shape[1] / working))), 1)
