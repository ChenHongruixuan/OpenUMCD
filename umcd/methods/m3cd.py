"""M3CD: Markov model for multimodal change detection (Touati, Mignotte and Dahmane, IEEE TIP 29, 2020).

Two places are as different in one image as they are in the other, unless one of them has changed. So the observations are pairs of pixels: if
the difference between two pixels is not the same in both images, they should get different labels. Small and large disagreements follow an
exponential and a normal distribution. Their parameters come from iterative conditional estimation, the labels from simulated annealing with
three starts: the labels with the lowest energy are kept.

Python version of the C++ code by the authors (http://www-labs.iro.umontreal.ca/~mignotte/). For its licence see THIRD_PARTY.md; the authors
ask not to use it for commercial purposes without consent."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from numba import njit

from ..core.images import enlarge
from ..core.markov import fitted, grey8, match_histogram, without_small_regions
from ..parallel import THREADS

INFO = dict(name='M3CD', venue='IEEE TIP 2020', doi='10.1109/TIP.2019.2933747', idea='pairs of pixels keep their difference unless one has changed',
            code='http://www-labs.iro.umontreal.ca/~mignotte/ResearchMaterial/index.html#M3CD')


@dataclass
class Config:
    reach: int = 20                    # distance between the pixels of a pair
    spatial: float = 0.1               # weight of the 3 x 3 neighbourhood
    factor: float = 1.5                # mean of the exponential distribution, relative to the mean disagreement
    sweeps: int = 1000                 # rounds of simulated annealing for each of the three starts
    min_region: int = 0                # smaller regions (pixels) are given to the surrounding class
    side: int = 450                    # images are reduced by the whole number of times that this fits into their longer side; 0: never
    bands: tuple | None = None         # ((bands of the first image), (bands of the second one)); None: the mean of all
    seed: int = 0                      # of the random numbers


def spectrum(g, size=16, rings=8, angles=8):
    """Magnitudes of the cosine transform of the window around every pixel, averaged over quarter circles: (rings, H, W)."""
    import cv2
    h = size // 2
    x = np.pad(g.astype(np.float32), h, mode='wrap')
    basis = np.sqrt(2 / size) * np.cos(np.pi * (np.arange(size) + 0.5) * np.arange(size)[:, None] / size).astype(np.float32)
    basis[0] /= np.sqrt(2)
    weight = {}
    for r in range(rings):
        for t in range(angles + 1):
            y, z = r * np.sin(t * np.pi / (2 * angles)), r * np.cos(t * np.pi / (2 * angles))
            i, j, u, v = int(y), int(z), y - int(y), z - int(z)
            for p, q, c in ((i, j, (1 - u) * (1 - v)), (i, j + 1, (1 - u) * v), (i + 1, j, u * (1 - v)), (i + 1, j + 1, u * v)):
                if c > 1e-9:
                    weight.setdefault((p, q), {})[r] = weight.get((p, q), {}).get(r, 0) + c / (angles * size)
    out = np.zeros((rings, *g.shape), np.float32)
    for (p, q), w in weight.items():
        d = np.abs(cv2.sepFilter2D(x, cv2.CV_32F, basis[q], basis[p], anchor=(h, h), borderType=cv2.BORDER_REPLICATE))[h:h + g.shape[0], h:h + g.shape[1]]
        for r, c in w.items():
            out[r] += c * d
    return out


def disagreement(a, b, reach):
    """For eight pixels in the distance `reach`: how much more different they are from the centre in one image than in the other, (H, W, 8)."""
    fa, fb = spectrum(a), spectrum(b)
    H, W = a.shape
    out = []
    for p in (-reach, 0, reach):
        for q in (-reach, 0, reach):
            if p or q:
                i, j = np.clip(np.arange(H) + p, 0, H - 1)[:, None], np.clip(np.arange(W) + q, 0, W - 1)
                out.append(np.abs(np.abs(fa - fa[:, i, j]).sum(0) - np.abs(fb - fb[:, i, j]).sum(0)))
    return np.stack(out, 2)


@njit(cache=True)
def _uniform(k):
    """The k-th number of a pseudorandom sequence in [0, 1) (SplitMix64)."""
    z = np.uint64(k) * np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return float(z >> np.uint64(11)) / 9007199254740992.0


@njit(cache=True)
def _bias(gain, lab, i, j, r, spatial):
    """Energy of the label 'changed' minus that of 'unchanged' for one pixel."""
    H, W = lab.shape
    e, k = 0.0, 0
    for p in (-r, 0, r):
        for q in (-r, 0, r):
            if p or q:
                same = lab[min(max(i + p, 0), H - 1), min(max(j + q, 0), W - 1)]
                e += -gain[i, j, k] if same else gain[i, j, k]
                k += 1
    ones = -lab[i, j]
    for p in (-1, 0, 1):
        for q in (-1, 0, 1):
            ones += lab[(i + p) % H, (j + q) % W]
    return e + spatial * (8 - 2 * ones)


@njit(nogil=True, cache=True)
def _sweep(gain, lab, r, spatial, temperatures, start):
    """Gibbs sampling, one round per temperature. Pixels are visited in 16 groups without pairs inside; each group is done at once."""
    H, W = lab.shape
    new = lab.copy()
    for t in range(len(temperatures)):
        for g in range(16):
            for i in range(H):
                if i % 2 != g & 1 or (i // r) % 2 != (g >> 1) & 1:
                    continue
                for j in range((g >> 2) & 1, W, 2):
                    if (j // r) % 2 == (g >> 3) & 1:
                        e = _bias(gain, lab, i, j, r, spatial) / temperatures[t]
                        u = _uniform((start + t) * H * W + i * W + j + 1)
                        new[i, j] = 1 if u * (1 + np.exp(min(e, 700.0))) < 1 else 0
            for i in range(H):
                if i % 2 == g & 1 and (i // r) % 2 == (g >> 1) & 1:
                    lab[i] = new[i]
    return lab


@njit(nogil=True, cache=True)
def _biases(gain, lab, r, spatial):
    out = np.empty(lab.shape)
    for i in range(lab.shape[0]):
        for j in range(lab.shape[1]):
            out[i, j] = _bias(gain, lab, i, j, r, spatial)
    return out


def differs(lab, r):
    """Which of the eight pairs of every pixel have two labels, (H, W, 8)."""
    H, W = lab.shape
    at = lambda p, q: lab[np.clip(np.arange(H) + p, 0, H - 1)[:, None], np.clip(np.arange(W) + q, 0, W - 1)]
    return np.stack([lab != at(p, q) for p in (-r, 0, r) for q in (-r, 0, r) if p or q], 2)


def gains(d, mean0, mean1, var1):
    """Cost of a pair with two labels (normal) minus that of a pair with one (exponential)."""
    return ((0.5 * np.log(2 * np.pi * var1) + (d - mean1) ** 2 / (2 * var1) - np.log(mean0) - d / mean0) / 8).astype(np.float32)


def run(pair, cfg: Config = Config()) -> dict:
    a, b = (grey8(x) for x in fitted(pair, cfg.side, cfg.bands))
    a = match_histogram(a, b)
    b = match_histogram(b, a)
    r = min(cfg.reach, min(a.shape) // 2)
    d = disagreement(a, b, r)
    lab, mean = np.zeros(a.shape, np.int8), float(d.mean())
    model = (mean, 2 * mean, 1000.0)
    n = cfg.seed * 1000003
    for t in range(10):                                                                     # iterative conditional estimation
        lab = _sweep(gains(d, *model), lab, r, cfg.spatial, np.full(1, 0.15), n + t)
        two = differs(lab, r)
        if two.any():
            model = (cfg.factor * mean, float(d[two].mean()), max(float(d[two].var()), 1e-6))
    gain = gains(d, *model)

    def anneal(start, hot):
        x = _sweep(gain, start.astype(np.int8), r, cfg.spatial, np.geomspace(hot, 0.01, max(cfg.sweeps, 2)), n + 10)
        bias = _biases(gain, x, r, cfg.spatial)
        return np.where(x > 0, bias, -bias).sum(), x, bias

    starts = np.random.default_rng(cfg.seed).random(a.shape) < 0.5, lab, np.zeros(a.shape)
    with ThreadPoolExecutor(THREADS) as pool:
        _, lab, e = min(pool.map(anneal, starts, (1.25, 1.25, 0.5)), key=lambda found: found[0])
    if lab.mean() > 0.5:                                                                    # the labels can be swapped: changes are the smaller class
        lab, e = 1 - lab, -e
    cm = without_small_regions(lab > 0, cfg.min_region)
    return dict(change_map=enlarge(cm, pair.shape, nearest=True) > 0, difference=enlarge(-e, pair.shape))
