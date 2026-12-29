"""X-Net: deep image translation with an affinity-based change prior (Luppino et al., IEEE TGRS 60, 2022).

Two convolutional networks translate each image into the domain of the other one. They are trained on patches of the image pair, and a pixel counts
less the more likely it has changed. This change prior comes from affinity matrices at first, and from the networks themselves later on. The
translation errors, smoothed by a conditional random field, are the changes.

PyTorch version, written with reference to the paper and the TensorFlow code by Luigi T. Luppino
(https://github.com/llu025/Heterogeneous_CD/tree/master/legacy/Deep_Image_Translation). On a GPU, the training is that of the paper: 2400 steps with
10 patches of 100 x 100 pixels and a learning rate of 1e-5. On a CPU, it is shorter: 240 steps with 8 patches of 32 x 32 pixels and 1e-3."""
from __future__ import annotations

from dataclasses import dataclass

from ..core import crf
from ..core.affinity import change_prior
from ..core.networks import Patches, convolutions, device_of, error, evaluation, scaled, schedule, tensor
from ..core.threshold import finish

INFO = dict(name='X-Net', venue='IEEE TGRS 2022', doi='10.1109/TGRS.2021.3056196', idea='two networks that translate the images into each other',
            code='https://github.com/llu025/Heterogeneous_CD/tree/master/legacy/Deep_Image_Translation')


@dataclass
class Config:
    training: str = 'auto'             # 'full': training of the paper; 'short': see above; 'auto': full on a GPU, short on a CPU
    steps: int | None = None           # training steps; the change prior is replaced after one and after two thirds of them. None: set by training
    batch: int | None = None           # patches in a step
    side: int | None = None            # side of the patches
    lr: float | None = None            # learning rate
    translation: float = 3.0           # weight of the translation loss
    cycle: float = 2.0                 # weight of the cycle loss: an image that is translated and translated back should be the same
    decay: float = 1e-3                # weight decay
    dropout: float = 0.2
    layers: tuple = (100, 50, 20)      # filters of the convolutions before the last one
    affinity: int = 20                 # side of the patches of the first change prior
    log: bool = True                   # logarithm of SAR images
    working: float | None = None       # number of pixels at which the method works; larger images are reduced. None: set by training
    device: str = 'auto'               # 'cpu', 'cuda', or 'auto': the GPU if PyTorch finds one
    seed: int = 0                      # of the random numbers


def run(pair, cfg: Config = Config()) -> dict:
    import torch
    torch.manual_seed(cfg.seed)
    device = device_of(cfg.device)
    cfg = schedule(cfg, device)
    images = scaled(pair, cfg)
    side = min(cfg.side, *images[0].shape[:2])
    x, y, change = (tensor(z).to(device) for z in (*images, change_prior(*images, cfg.affinity)[..., None]))
    f, g = (convolutions((len(a), *cfg.layers, len(b)), cfg.dropout, torch.nn.Tanh()).to(device) for a, b in ((x, y), (y, x)))     # f: first to second domain
    weights = [*f.parameters(), *g.parameters()]
    adam = torch.optim.Adam(weights, cfg.lr, weight_decay=cfg.decay)
    patches = Patches(side, cfg.batch, cfg.seed)

    def difference():
        with evaluation(f, g):
            return (error(x, g(y)) + error(y, f(x)))[None] / 2

    for step in range(cfg.steps):
        if step in (cfg.steps // 3, 2 * cfg.steps // 3):
            change = difference()
        a, b, c = patches(x, y, change)
        ab, ba = f(a), g(b)
        translation = ((1 - c) * (ab - b) ** 2).mean() + ((1 - c) * (ba - a) ** 2).mean()
        cycle = ((g(ab) - a) ** 2).mean() + ((f(ba) - b) ** 2).mean()
        adam.zero_grad()
        (cfg.translation * translation + cfg.cycle * cycle).backward()
        torch.nn.utils.clip_grad_norm_(weights, 1.0)
        adam.step()
    return finish(crf.smooth(difference()[0].cpu().numpy(), images), pair.shape)
