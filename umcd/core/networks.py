"""What the methods with neural networks share. The networks are trained on the image pair itself, without any labels."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace

import numpy as np

from .images import logarithm, reduction, shrink

TRAINING = {                                                                   # of X-Net and ACE-Net; full: that of the paper
    'full': dict(steps=2400, batch=10, side=100, lr=1e-5, working=1.3e6),
    'short': dict(steps=240, batch=8, side=32, lr=1e-3, working=3e5)}


def device_of(name):
    """torch.device for 'cpu', 'cuda', 'cuda:1' ..., or 'auto': the GPU if PyTorch finds one, otherwise the CPU."""
    import torch
    found = torch.cuda.is_available()
    if name.startswith('cuda') and not found:
        raise ValueError('PyTorch finds no GPU. A version for your GPU: https://pytorch.org/get-started/locally')
    return torch.device(name if name != 'auto' else 'cuda' if found else 'cpu')


def schedule(cfg, device):
    """cfg with the values of TRAINING where they are None."""
    kind = cfg.training if cfg.training != 'auto' else 'short' if device.type == 'cpu' else 'full'
    if kind not in TRAINING:
        raise ValueError(f"training is 'auto', 'full' or 'short', not {kind!r}")
    return replace(cfg, **{k: v for k, v in TRAINING[kind].items() if getattr(cfg, k) is None})


def scale(img, kind, clip=3.0):
    """float32 image with values from -1 to 1: logarithm for SAR, and every band is cut at its mean -+ clip standard deviations."""
    x = logarithm(img, kind)
    f = x.reshape(-1, x.shape[2])
    m, s = f.mean(0, dtype=np.float64), f.std(0, dtype=np.float64)
    lo, hi = np.maximum(f.min(0), m - clip * s), np.minimum(f.max(0), m + clip * s)
    return (2 * (np.clip(x, lo, hi) - lo) / np.maximum(hi - lo, 1e-6) - 1).astype(np.float32)


def scaled(pair, cfg):
    """Both images, reduced to about cfg.working pixels, with values from -1 to 1. cfg.log: with the logarithm of SAR images."""
    s = reduction(pair.shape, cfg.working)
    return [scale(shrink(z.astype(np.float32), s), k if cfg.log else 'opt') for z, k in ((pair.t1, pair.type_t1), (pair.t2, pair.type_t2))]


def tensor(x):
    """(H, W, C) array -> (C, H, W) tensor."""
    import torch
    return torch.from_numpy(np.moveaxis(x, 2, 0).copy())


def convolutions(sizes, dropout, last):
    """3 x 3 convolutions with leaky ReLU and dropout between them. sizes: number of bands before the first and after every convolution;
    last: activation at the end."""
    import torch
    from torch import nn
    layers = []
    for a, b in zip(sizes, sizes[1:]):
        c = nn.Conv2d(a, b, 3, padding=1)
        std = (2 / (9 * a)) ** 0.5
        nn.init.trunc_normal_(c.weight, std=std, a=-2 * std, b=2 * std)
        nn.init.zeros_(c.bias)
        layers += [c, nn.LeakyReLU(0.3), nn.Dropout(dropout)]
    return nn.Sequential(*layers[:-2], last).to(memory_format=torch.channels_last)


class Patches:
    """Random patches (count, C, side, side) at the same places of several images (C, H, W), turned and flipped at random."""

    def __init__(self, side, count, seed):
        import torch
        o = torch.arange(side * side).view(side, side)
        turned = torch.stack([torch.rot90(q, k) for q in (o, o.flip(0)) for k in range(4)])
        self.rows, self.cols, self.side, self.count = turned // side, turned % side, side, count
        self.random = torch.Generator().manual_seed(seed)

    def __call__(self, *images):
        import torch
        H, W = images[0].shape[1:]
        draw = lambda n: torch.randint(0, n, (self.count, 1, 1), generator=self.random)
        t = draw(8)[:, 0, 0]
        i = (draw(H - self.side + 1) + self.rows[t]) * W + draw(W - self.side + 1) + self.cols[t]
        return [z.flatten(1)[:, i].movedim(1, 0) for z in images]


@contextmanager
def evaluation(*networks):
    """Without dropout and gradients."""
    import torch
    for m in networks:
        m.eval()
    with torch.no_grad():
        yield
    for m in networks:
        m.train()


def error(a, b, clip=3.0):
    """Euclidean distance between the bands of two images (C, H, W) at every pixel, cut at mean + clip standard deviations, divided by its maximum."""
    d = (a - b).square().sum(0).sqrt()
    d = d.clamp(max=d.mean() + clip * d.std())
    return d / d.max().clamp(min=1e-12)
