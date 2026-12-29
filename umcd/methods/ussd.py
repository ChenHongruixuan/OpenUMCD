"""USSD: unsupervised spatial self-similarity difference (Zhu et al., Pattern Recognition 149, 2024).

An image is cut into blocks, and every pixel is compared with the pixels at the same place in all other blocks. The differences form a vector that
does not depend on the sensor as much as the pixel values do. The vectors of the two images are compared in size, where a pixel counts only if it is
among the dark (or the bright) ones of its image, and in direction. Both comparisons are multiplied.

Written with reference to the paper and the MATLAB code by Linye Zhu (https://github.com/zhuzhu94854693/USSD)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.images import reduction, shrink
from ..core.superpixels import rescale
from ..core.threshold import finish, otsu

INFO = dict(name='USSD', venue='Pattern Recognition 2024', doi='10.1016/j.patcog.2023.110237',
            idea='differences between a pixel and the other blocks of its image, compared in size and direction',
            code='https://github.com/zhuzhu94854693/USSD')


@dataclass
class Config:
    blocks: int = 10                   # blocks along each side of the image
    keep: str = 'dark'                 # pixels of each image whose difference in size counts: the 'dark' or the 'bright' ones (Otsu)
    spatial: float = 2.0               # standard deviation of the bilateral filter, in pixels
    tonal: float = 0.1                 # the same in the values of the maps, which are between 0 and 1
    log: tuple | None = None           # logarithm of the first and of the second image, for example (True, False); None: of the SAR images
    bands: tuple | None = None         # ((bands of the first image), (bands of the second one)); None: all
    clip: float = 0.0                  # percent of the pixels of every band that are cut at both ends
    working: float = 6e5               # number of pixels at which the method works; larger images are reduced


def unit(z):
    return (z - z.min()) / max(z.max() - z.min(), 1e-12)


class Blocks:
    """Cuts an image into n x n blocks of the same size, and joins them again."""

    def __init__(self, shape, n):
        self.shape = shape
        self.h, self.w = (max(int(round(s / n)), 1) for s in shape)
        self.nh, self.nw = -(-shape[0] // self.h), -(-shape[1] // self.w)

    def cut(self, x):
        """(blocks, pixels of a block * bands)"""
        import cv2
        x = cv2.resize(x, (self.nw * self.w, self.nh * self.h), interpolation=cv2.INTER_CUBIC)
        return x.reshape(self.nh, self.h, self.nw, self.w, -1).transpose(0, 2, 1, 3, 4).reshape(self.nh * self.nw, -1)

    def join(self, z):
        """Mean over the bands (H, W)."""
        import cv2
        z = z.reshape(self.nh, self.nw, self.h, self.w, -1).mean(4).transpose(0, 2, 1, 3).reshape(self.nh * self.h, -1)
        return cv2.resize(z, self.shape[::-1], interpolation=cv2.INTER_CUBIC)


def compare(a, b):
    """Mean differences to the other blocks in both images, and the angle between the two vectors of differences. a, b: (blocks, values)."""
    size, angle = [np.empty(a.shape), np.empty(b.shape)], np.empty(a.shape)
    for i in range(len(a)):
        u, v = np.abs(a - a[i]), np.abs(b - b[i])
        for z, d in zip(size, (u, v)):
            z[i] = d.sum(0) / max(len(d) - 1, 1)
        u, v = u - u.mean(0), v - v.mean(0)
        c = (u * v).sum(0) / np.sqrt(np.maximum((u * u).sum(0) * (v * v).sum(0), 1e-24))
        angle[i] = np.arccos(np.clip(c, -1, 1))
    return size, angle


def run(pair, cfg: Config = Config()) -> dict:
    import cv2
    s = reduction(pair.shape, cfg.working)
    logs, bands = cfg.log or (pair.type_t1 == 'sar', pair.type_t2 == 'sar'), cfg.bands or (slice(None),) * 2
    x, y = (shrink(rescale(z[..., k], 'sar' if g else 'opt', cfg.clip), s) for z, k, g in zip((pair.t1, pair.t2), bands, logs))
    if x.shape[2] != y.shape[2]:
        x, y = x.mean(2, keepdims=True), y.mean(2, keepdims=True)
    b = Blocks(x.shape[:2], cfg.blocks)
    a = [b.cut(z).astype(np.float64) for z in (x, y)]
    size, angle = compare(*a)
    size = [unit(b.join(z)) for z in size]
    for k, z in enumerate(a):
        z = b.join(z)
        size[k] = size[k] * ((z < otsu(z)) == (cfg.keep == 'dark'))
    smooth = lambda z: unit(cv2.bilateralFilter(unit(z).astype(np.float32), 21, cfg.tonal, cfg.spatial))
    return finish(smooth(np.abs(size[0] - size[1])) * smooth(b.join(angle)), pair.shape)
