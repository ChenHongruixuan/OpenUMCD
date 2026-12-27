"""FD-MCD: Fourier domain structural relationship analysis (Chen et al., ISPRS JPRS 198, 2023).

  1. align the two images linearly, so that both have the same channels, signs and scales
  2. local difference: amplitudes of the Fourier transform of the window around every pixel, compared between the images
  3. nonlocal difference: the object means of these amplitudes are the vertices of one similarity graph per image. Every signal is filtered in
     the graph Fourier domain with its own graph and with that of the other image, and the results are compared. Vertices that look
     changed lose their edges, and the step is repeated
  4. fuse both maps: low frequencies weighted by their variance, high frequencies from the map that is smoother there
  5. Otsu threshold; closing and opening"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from numba import njit

from ..core.align import align
from ..core.images import enlarge, prepare, reduction, shrink
from ..core.matching import WORKERS
from ..core.segment import Objects, slic, stack_pair
from ..core.threshold import binarise, otsu

INFO = dict(name='FD-MCD', venue='ISPRS JPRS 2023', doi='10.1016/j.isprsjprs.2023.03.004', idea='structural relationships in the Fourier and the graph Fourier domain')


@dataclass
class Config:
    window: int = 7                    # w: side of the window, odd
    modes: int = 100                   # S: number of graph Fourier modes
    order: int = 2                     # K: order of the Chebyshev filter
    scales: tuple = (1500,)            # number of objects; several numbers: the nonlocal maps are averaged
    classes: int = 0                   # Otsu classes, the top one is 'changed'; 0: 2 or 3, chosen automatically
    close: float = 0.0                 # diameter of the disc of the closing, times the diameter of a median object
    open: float = 0.75                 # the same for the opening by reconstruction
    bandwidth: float = 6.0             # of the graph, times the mean squared distance of unchanged vertices
    rounds: int = 2                    # how often the graph is built
    cutoff: float = 0.065              # half width of the low-pass filter, divided by the longer side of the image
    compactness: float = 0.3           # of the objects
    working: float = 6e5               # number of pixels at which the method works; larger images are reduced


# ------------------------------------------------------------------------------------------------------------ local
def frequencies(w: int):
    """One half plane of the frequencies of a w x w window (w odd) and how often each occurs in the full plane."""
    r = w // 2
    return [(u, v, 1 if u == v == 0 else 2) for u in range(r + 1) for v in range(-r if u else 0, r + 1)]


def mirror(img: np.ndarray, w: int) -> np.ndarray:
    r = w // 2
    return np.pad(img, ((r, r), (r, r), (0, 0)), 'reflect')


def amplitude(img: np.ndarray, w: int, u: int, v: int) -> np.ndarray:
    """Amplitude of one Fourier coefficient of the window around every pixel. img: result of mirror().

    One coefficient of all windows is a box filter of the image multiplied by a complex exponential."""
    import cv2
    h, wd, c = img.shape
    r = w // 2
    a, b = 2 * np.pi * u / w * np.arange(h)[:, None], 2 * np.pi * v / w * np.arange(wd)[None]
    e = np.cos(a) * np.cos(b) - np.sin(a) * np.sin(b), np.sin(a) * np.cos(b) + np.cos(a) * np.sin(b)
    re, im = (cv2.boxFilter(img * z.astype(np.float32)[..., None], -1, (w, w)).reshape(h, wd, c)[r:h - r, r:wd - r] for z in e)
    return np.sqrt(re * re + im * im)


@njit(nogil=True, cache=True)
def _object_sums(x, lab, n):
    h, w, c = x.shape
    out = np.zeros((n, c))
    for i in range(h):
        for j in range(w):
            for q in range(c):
                out[lab[i, j], q] += x[i, j, q]
    return out


def analyse_spectra(x, y, gx, gy, objects, w):
    """One pass over the frequencies: the local difference map of x and y, and the object means of the amplitudes of gx and gy for every
    segmentation. x and y have the same bands, gx and gy all bands of each image."""
    x, y, gx, gy = (mirror(z, w) for z in (x, y, gx, gy))

    def one(freq):
        u, v, m = freq
        d = m * ((amplitude(x, w, u, v) - amplitude(y, w, u, v)) ** 2).sum(2)
        g = [amplitude(z, w, u, v) for z in (gx, gy)]
        return d, [[np.sqrt(m) * _object_sums(z, o.lab, o.n) / o.size[:, None] for z in g] for o in objects]
    total, parts = 0, []
    with ThreadPoolExecutor(WORKERS) as pool:
        for d, f in pool.map(one, frequencies(w)):
            total = total + d
            parts.append(f)
    return np.sqrt(total), [[np.concatenate([p[i][q] for p in parts], 1) for q in (0, 1)] for i in range(len(objects))]


# --------------------------------------------------------------------------------------------------------- nonlocal
def transfer(lam: np.ndarray, order: int) -> np.ndarray:
    """T_0 + ... + T_K, the sum of the Chebyshev polynomials."""
    a, b = np.ones_like(lam), lam
    out = a + b if order else a
    for _ in range(order - 1):
        a, b = b, 2 * lam * b - a
        out = out + b
    return out


def graph_modes(f: np.ndarray, unchanged: np.ndarray, cfg: Config):
    """First S eigenvectors of the normalised Laplacian of a graph whose edges end at unchanged vertices.

    Returns the indices t of the vertices with incoming edges, the modes on all vertices, the modes on t, and their eigenvalues, rescaled to
    [-1, 1]. The modes reach a vertex without incoming edges through its edges to t."""
    from scipy.spatial.distance import cdist
    t = np.flatnonzero(unchanged)
    d = cdist(f, f[t], 'sqeuclidean')
    w = np.exp(-d / max(cfg.bandwidth * d[t].mean(), 1e-30))
    g = np.sqrt(np.maximum(w.sum(1), 1e-300))
    a = w / g[:, None] / g[t]                                              # D^-1/2 W D^-1/2 = I - L
    mu, u = np.linalg.eigh(a[t])
    lam = 2 * (1 - mu) / max(1 - mu[0], 1e-12) - 1
    k = np.argsort(-mu)[:cfg.modes]
    modes = a @ (u[:, k] / np.where(mu[k] > 1e-3, mu[k], np.inf))
    modes[t] = u[:, k]
    return t, modes, u[:, k], lam[k]


def nonlocal_difference(fx, fy, unchanged, size, cfg: Config) -> np.ndarray:
    """unchanged: vertices that the local map calls unchanged; size: pixels per object."""
    for _ in range(cfg.rounds):
        graphs = [graph_modes(f, unchanged, cfg) for f in (fx, fy)]
        d = 0
        for f in (fx, fy):
            a, b = (modes @ (transfer(lam, cfg.order)[:, None] * (base.T @ f[t])) for t, modes, base, lam in graphs)
            d = d + np.linalg.norm(a - b, axis=1) / f.shape[1]
        unchanged = d <= otsu(d, weights=size)
    return d


# ----------------------------------------------------------------------------------------------------------- fusion
def low_pass(d: np.ndarray, cutoff: float) -> np.ndarray:
    """Ideal low-pass filter: a square of half width cutoff * longer side in the centre of the spectrum."""
    import scipy.fft as sf
    h, w = d.shape
    r = cutoff * max(h, w)
    keep = (np.abs(sf.fftfreq(h) * h) <= r)[:, None] & (sf.rfftfreq(w) * w <= r)[None]
    return sf.irfft2(sf.rfft2(d, workers=WORKERS) * keep, d.shape, workers=WORKERS)


def frequency_fusion(local: np.ndarray, nonlocal_: np.ndarray, cutoff: float, window: int) -> np.ndarray:
    import cv2
    a, b = ((d - d.min()) / max(float(np.ptp(d)), 1e-12) for d in (np.asarray(z, np.float64) for z in (local, nonlocal_)))
    la, lb = low_pass(a, cutoff), low_pass(b, cutoff)
    va, vb = la.var(), lb.var()
    low = (va * la + vb * lb) / max(va + vb, 1e-12)
    ha, hb = a - la, b - lb
    box = lambda z: cv2.boxFilter(z, -1, (window, window))
    spread = lambda z: box(z * z) - box(z) ** 2
    high = np.where(spread(ha) <= spread(hb), ha, hb)
    return low + high - low_pass(high, cutoff)


def run(pair, cfg: Config = Config()) -> dict:
    s = reduction(pair.shape, cfg.working)
    x, y = shrink(prepare(pair.t1, pair.type_t1), s), shrink(prepare(pair.t2, pair.type_t2), s)
    objects = [Objects(slic(stack_pair(x, y, 1.0), n, cfg.compactness)) for n in cfg.scales]
    gx, gy = x - x.min((0, 1)), y - y.min((0, 1))                          # non-negative values
    x, y = align(x, y, objects[len(objects) // 2])
    lo = np.minimum(x.min((0, 1)), y.min((0, 1)))

    local, features = analyse_spectra(x - lo, y - lo, gx, gy, objects, cfg.window)
    nonlocal_ = 0
    for o, (fx, fy) in zip(objects, features):
        prior = o.mean(local)[:, 0]
        d = nonlocal_difference(fx, fy, prior <= otsu(prior, weights=o.size), o.size, cfg)
        nonlocal_ = nonlocal_ + o.paint(d / np.average(d, weights=o.size)) / len(objects)

    local, nonlocal_, di = (enlarge(d, pair.shape) for d in (local, nonlocal_, frequency_fusion(local, nonlocal_, cfg.cutoff, cfg.window)))
    size = s * float(np.sqrt(np.median(objects[len(objects) // 2].size)))
    return {'change_map': binarise(di, size, cfg), 'difference': di, 'local': local, 'nonlocal': nonlocal_}
