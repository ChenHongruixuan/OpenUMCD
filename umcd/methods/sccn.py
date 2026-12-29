"""SCCN: symmetric convolutional coupling network (Liu et al., IEEE TNNLS 29, 2018).

Each image has a network of its own: a 3 x 3 convolution and three coupling layers, which are 1 x 1 convolutions, all with sigmoids. Denoising
autoencoders give the networks their first weights, one layer after the other: they learn to restore images with speckle (SAR) or Gaussian noise
(optical). One network then stays as it is, and the other one learns to give the same features at the unchanged pixels. The training and the choice
of the unchanged pixels take turns: a pixel is unchanged if the distance between its features in the two images is below a threshold. When nothing
improves any more, this distance is the change level, and a threshold gives the change map. Implemented from the paper, with PyTorch."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..core.images import reduction, shrink
from ..core.networks import device_of
from ..core.threshold import finish, otsu, otsu_top
from ..parallel import limited

INFO = dict(name='SCCN', venue='IEEE TNNLS 2018', doi='10.1109/TNNLS.2016.2636227', idea='two networks, one of which learns to give the same features as the other',
            code='')


@dataclass
class Config:
    swap: bool = False                 # False: the network of the SAR image learns; that of the first image if both or none are SAR. True: the other one
    width: int = 20                    # feature maps of every layer
    depth: int = 3                     # coupling layers after the 3 x 3 convolution
    threshold: float = 0.0             # lambda of the paper: pixels with a smaller distance are taken as unchanged; 0: 0.15 for a SAR and an optical
                                       # image, 0.1 for two images of a kind
    looks: float = 4.0                 # number of looks of the SAR images; the fewer, the stronger the speckle
    noise: float = 0.1                 # standard deviation of the noise for the other images, which have values from about -1 to 1
    restore: int = 1000                # training steps of every autoencoder
    first: int = 1500                  # training steps before the unchanged pixels are chosen for the first time; all pixels count, with random weights
    couple: int = 500                  # training steps before every further choice
    rounds: int = 10                   # highest number of choices
    lr_restore: float = 1e-2           # learning rates
    lr_couple: float = 1e-3
    batch: int = 2048                  # pixels in a step
    working: float = 3e5               # number of pixels at which the method works; larger images are reduced
    classes: int = 3                   # Otsu threshold with 2 or 3 classes; the top one is 'changed'
    device: str = 'auto'               # 'cpu', 'cuda', or 'auto': the GPU if PyTorch finds one
    seed: int = 0                      # of the random numbers


def stretch(img, clip=3.0):
    """float32 image: every band is cut at its mean -+ clip standard deviations, then its mean -+ 2 standard deviations become -1 and 1. Also the
    values that zeros get."""
    f = img.reshape(-1, img.shape[2]).astype(np.float64)
    m, s = f.mean(0), f.std(0)
    f = np.clip(f, m - clip * s, m + clip * s)
    m, s = f.mean(0), np.maximum(2 * f.std(0), 1e-6)
    return ((f - m) / s).astype(np.float32).reshape(img.shape), (-m / s).astype(np.float32)


def neighbourhood(x):
    """Every pixel with the 3 x 3 pixels around it, all bands one after the other: (H * W, 9 * bands)."""
    p, (H, W) = np.pad(x, ((1, 1), (1, 1), (0, 0)), 'reflect'), x.shape[:2]
    return np.concatenate([p[a:a + H, b:b + W] for a in range(3) for b in range(3)], 2).reshape(H * W, -1)


def corruption(kind, zero, cfg, device):
    """Function that adds noise to pixels with their neighbours: random factors for SAR images, random terms for all others."""
    import torch
    if kind == 'sar':
        looks = torch.tensor(float(cfg.looks), device=device)
        zero, speckle = torch.from_numpy(np.tile(zero, 9)).to(device), torch.distributions.Gamma(looks, looks)
        return lambda v: zero + (v - zero) * speckle.sample(v.shape)
    return lambda v: v + cfg.noise * torch.randn_like(v)


def features(v, layers):
    """Output of a network. layers: weights and biases; for a pixel with its neighbours, the first one is a convolution."""
    import torch
    for w, b in layers:
        v = torch.sigmoid(torch.nn.functional.linear(v, w, b))
    return v


def pretrain(x, corrupt, cfg):
    """Weights of a network, and the features of the image x. Every layer learns to restore its input, the features from the layer below, when the image
    is noisy. The decoder has the same weights as the layer."""
    import torch
    linear, layers, clean = torch.nn.functional.linear, [], x
    for _ in range(cfg.depth + 1):
        w = torch.nn.init.xavier_uniform_(torch.empty(cfg.width, clean.shape[1])).to(x.device)
        b, c = torch.zeros(cfg.width, device=x.device), clean.mean(0)
        adam = torch.optim.Adam([z.requires_grad_() for z in (w, b, c)], cfg.lr_restore)
        for _ in range(cfg.restore):
            i = torch.randint(0, len(x), (cfg.batch,), device=x.device)
            h = torch.sigmoid(linear(features(corrupt(x[i]), layers), w, b))
            loss = (linear(h, w.T, c) - clean[i]).square().sum(1).mean()
            adam.zero_grad()
            loss.backward()
            adam.step()
        layers.append((w.detach(), b.detach()))
        clean = features(clean, layers[-1:])
    return layers, clean


def couple(x, layers, target, cfg):
    """Distances between the features of the image x and `target`, those of the other image, after the training of the network of x."""
    import torch
    layers = [(w.clone().requires_grad_(), b.clone().requires_grad_()) for w, b in layers]
    distance = lambda a, b: (a - b).square().sum(1).add(1e-12).sqrt()
    adam = torch.optim.Adam([z for layer in layers for z in layer], cfg.lr_couple)
    weight, last = torch.rand(len(x), device=x.device), None                              # weight: probability that a pixel has not changed
    for _ in range(cfg.rounds):
        use = weight.nonzero()[:, 0]
        if len(use) == 0:
            break
        for _ in range(cfg.first if last is None else cfg.couple):
            i = use[torch.randint(0, len(use), (cfg.batch,), device=x.device)]
            loss = (weight[i] * distance(features(x[i], layers), target[i])).mean()
            adam.zero_grad()
            loss.backward()
            adam.step()
        with torch.no_grad():
            d = distance(features(x, layers), target)
        weight = (d < cfg.threshold).float()
        value = (weight * (d - cfg.threshold)).mean().item()                              # the objective of the paper, per pixel
        if last is not None and abs(value - last) <= 1e-3 * abs(value):
            break
        last = value
    return d


def run(pair, cfg: Config = Config()) -> dict:
    import torch
    torch.manual_seed(cfg.seed)
    s, kinds, parts, device = reduction(pair.shape, cfg.working), (pair.type_t1, pair.type_t2), [], device_of(cfg.device)
    cfg = replace(cfg, threshold=cfg.threshold or (0.1 if kinds[0] == kinds[1] else 0.15))
    images = [shrink(z.astype(np.float32), s) for z in (pair.t1, pair.t2)]
    learner = int((kinds == ('opt', 'sar')) != cfg.swap)                                  # 0 or 1: the image whose network learns
    with limited(1):                                                                      # the batches are small
        for k in (learner, 1 - learner):
            x, zero = stretch(images[k])
            x = torch.from_numpy(neighbourhood(x)).to(device)
            parts.append((x, *pretrain(x, corruption(kinds[k], zero, cfg, device), cfg)))
        (x, layers, _), (_, _, target) = parts
        distance = couple(x, layers, target, cfg)
    return finish(distance.cpu().numpy().reshape(images[0].shape[:2]), pair.shape, {2: otsu, 3: otsu_top}[cfg.classes])
