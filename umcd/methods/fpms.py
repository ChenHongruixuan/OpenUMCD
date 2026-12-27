"""FPMS: fractal projection and Markovian segmentation (Mignotte, IEEE TGRS 58, 2020).

The image before is encoded by its own self-similarity: every block looks like some windows of the same image at half the
resolution. Decoding the image after with this code gives what it would look like if nothing had changed. The difference to the real
image, averaged over three block sizes, is split into two classes by EM and iterated conditional modes (ICM). Similar windows are
searched in the space of the first principal components.

Python version of the C++ code by Max Mignotte, Copyright (c) 2011 (http://www-labs.iro.umontreal.ca/~mignotte/). For its licence see THIRD_PARTY.md;
the author asks not to use it for commercial purposes without consent."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from ..core.markov import gaussian_cost, grey8, iterated_modes, mixture, stretch, without_small_regions

INFO = dict(name='FPMS', venue='IEEE TGRS 2020', doi='10.1109/TGRS.2020.2986239', idea='fractal coding of one image, decoded on the other',
            code='http://www-labs.iro.umontreal.ca/~mignotte/ResearchMaterial/index.html#FPMSMCD')


@dataclass
class Config:
    blocks: tuple = (8, 12, 16)        # block sizes
    knn: int = 5                       # similar windows; the best half is averaged
    eps: float = 10.0                  # tolerance of the approximate search
    rounds: int = 3                    # passes of the decoder
    smooth: int = 10                   # passes of a 3 x 3 binomial filter over the difference map
    potts: float = 1.0                 # weight of the neighbourhood in the segmentation
    min_region: int = 600              # smaller regions (pixels) are given to the surrounding class
    swap: bool = False                 # True: encode the second image and decode the first
    bands: tuple | None = None         # ((bands of the first image), (bands of the second one)); None: the mean of all
    components: int = 16               # principal components in which similar windows are searched
    seed: int = 0                      # of the random numbers


def symmetry(w, m):
    """One of the eight symmetries of a square, on the last two axes."""
    w = np.rot90(w, m % 4, (-2, -1))
    return w[..., ::-1] if m > 3 else w


def inverse(w, m):
    return np.rot90(w[..., ::-1] if m > 3 else w, -(m % 4), (-2, -1))


def encode(img, s, cfg):
    """Block positions, and for every block the position and symmetry of its most similar windows at half the resolution."""
    import cv2
    from scipy.spatial import cKDTree
    H, W = img.shape
    low = np.floor(img[:H // 2 * 2, :W // 2 * 2].reshape(H // 2, 2, W // 2, 2).mean((1, 3)) + 0.5).astype(np.float32)
    h, w = low.shape[0] - s + 1, low.shape[1] - s + 1
    rng = np.random.default_rng(cfg.seed)
    i, j = rng.integers(0, h, 20000), rng.integers(0, w, 20000)
    r = np.arange(s)
    sample = low[i[:, None, None] + r[None, :, None], j[:, None, None] + r[None, None]].reshape(len(i), -1)
    sample = np.concatenate([symmetry(sample.reshape(-1, s, s), m).reshape(len(i), -1)[m::8] for m in range(8)])       # samples in all eight symmetries
    _, v = np.linalg.eigh(sample.T @ sample / len(sample))
    basis = v[:, ::-1][:, :cfg.components].astype(np.float32)
    lib = np.stack([cv2.filter2D(low, cv2.CV_32F, b.reshape(s, s), anchor=(0, 0))[:h, :w].ravel() for b in basis.T], 1)
    tree = cKDTree(lib, balanced_tree=False, compact_nodes=False)
    n, m = H // s, W // s
    blocks = img[:n * s, :m * s].reshape(n, s, m, s).transpose(0, 2, 1, 3).reshape(n * m, s, s)
    d, k = zip(*(tree.query(inverse(blocks, t).reshape(n * m, -1) @ basis, cfg.knn, eps=cfg.eps) for t in range(8)))
    d, k = np.concatenate(d, 1), np.concatenate(k, 1)
    best = np.argpartition(d, cfg.knn - 1, 1)[:, :cfg.knn]
    k = np.take_along_axis(k, best, 1)
    where = np.stack(np.meshgrid(np.arange(n) * s, np.arange(m) * s, indexing='ij'), -1).reshape(-1, 2)
    return where, np.stack([k // w, k % w, best // cfg.knn], 2)


@njit(cache=True)
def _decode(img, s, where, code, order, rounds):
    """order[t][p]: index of the pixel of a window that symmetry t puts at position p."""
    out = img.copy()
    knn = code.shape[1]
    win = np.empty((knn, s * s), np.float32)
    err = np.empty(knn)
    for _ in range(rounds):
        for b in range(len(where)):
            i, j = where[b]
            for q in range(knn):
                r, c, t = 2 * code[b, q, 0], 2 * code[b, q, 1], code[b, q, 2]
                e = 0.0
                for p in range(s * s):
                    a = order[t, p]
                    y, x = r + 2 * (a // s), c + 2 * (a % s)
                    v = np.floor((out[y, x] + out[y, x + 1] + out[y + 1, x] + out[y + 1, x + 1]) / 4 + 0.5)
                    win[q, p] = v
                    e += (v - img[i + p // s, j + p % s]) ** 2
                err[q] = e
            best = np.argsort(err)[:max(knn // 2, 1)]
            for p in range(s * s):
                v = 0.0
                for q in best:
                    v += win[q, p]
                out[i + p // s, j + p % s] = np.floor(v / len(best) + 0.5)
    return out


def difference(before, after, s, cfg):
    where, code = encode(before, s, cfg)
    order = np.stack([symmetry(np.arange(s * s).reshape(s, s), m).ravel() for m in range(8)])
    return stretch(np.abs(after - _decode(after, s, where.astype(np.int64), code.astype(np.int64), order.astype(np.int64), cfg.rounds)))


def run(pair, cfg: Config = Config()) -> dict:
    import cv2
    i, j = cfg.bands or (slice(None),) * 2
    a, b = grey8(pair.t1[..., i]), grey8(pair.t2[..., j])
    if cfg.swap:
        a, b = b, a
    di = sum(difference(a, b, s, cfg) for s in cfg.blocks) / len(cfg.blocks)
    kernel = np.array([1, 2, 1], np.float32) / 4
    for _ in range(cfg.smooth):
        di = cv2.sepFilter2D(di.astype(np.float32), -1, kernel, kernel)
    _, m, s2 = mixture(di)
    cost = gaussian_cost(di, m, s2)
    lab = iterated_modes(cost, (cost[..., 1] < cost[..., 0]).astype(np.int64), cfg.potts, 39)
    return dict(change_map=without_small_regions(lab > 0, cfg.min_region), difference=di)
