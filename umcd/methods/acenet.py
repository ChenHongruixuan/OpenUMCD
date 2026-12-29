"""ACE-Net: adversarial cyclic encoders with an affinity-based change prior (Luppino et al., IEEE TGRS 60, 2022).

From the same paper as X-Net. Two autoencoders, one for each image, get a common code space: a discriminator tries to tell the codes of the two
images apart, and the encoders learn to prevent it. The encoder of one image and the decoder of the other one then translate between the images.
The training patches are weighted and the translation errors are turned into the change map as in X-Net.

PyTorch version, written with reference to the paper and the TensorFlow code by Luigi T. Luppino
(https://github.com/llu025/Heterogeneous_CD/tree/master/legacy/Deep_Image_Translation). On a GPU, the training is that of the paper: 2400 steps with
10 patches of 100 x 100 pixels and a learning rate of 1e-5. On a CPU, it is shorter: 240 steps with 8 patches of 32 x 32 pixels and 1e-3."""
from __future__ import annotations

from dataclasses import dataclass

from ..core import crf
from ..core.affinity import change_prior
from ..core.networks import Patches, convolutions, device_of, error, evaluation, scaled, schedule, tensor
from ..core.threshold import finish

INFO = dict(name='ACE-Net', venue='IEEE TGRS 2022', doi='10.1109/TGRS.2021.3056196', idea='two autoencoders with a common code space, aligned by a discriminator',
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
    reconstruction: float = 0.2        # weight of the reconstruction loss of the autoencoders
    adversarial: float = 1.0           # weight of the loss that aligns the codes
    decay: float = 1e-3                # weight decay
    dropout: float = 0.2
    layers: tuple = (100, 50, 20)      # filters of the encoders; the decoders have the reverse order
    critic: tuple = (64, 32, 16)       # filters of the discriminator
    affinity: int = 20                 # side of the patches of the first change prior
    log: bool = True                   # logarithm of SAR images
    working: float | None = None       # number of pixels at which the method works; larger images are reduced. None: set by training
    device: str = 'auto'               # 'cpu', 'cuda', or 'auto': the GPU if PyTorch finds one
    seed: int = 0                      # of the random numbers


def run(pair, cfg: Config = Config()) -> dict:
    import torch
    from torch import nn
    torch.manual_seed(cfg.seed)
    device = device_of(cfg.device)
    cfg = schedule(cfg, device)
    images = scaled(pair, cfg)
    side = min(cfg.side, *images[0].shape[:2])
    x, y, change = (tensor(z).to(device) for z in (*images, change_prior(*images, cfg.affinity)[..., None]))
    ex, ey = (convolutions((len(z), *cfg.layers), cfg.dropout, nn.Tanh()).to(device) for z in (x, y))
    dx, dy = (convolutions((*cfg.layers[::-1], len(z)), cfg.dropout, nn.Tanh()).to(device) for z in (x, y))
    critic = nn.Sequential(convolutions((cfg.layers[-1], *cfg.critic), cfg.dropout, nn.LeakyReLU(0.3)), nn.Flatten(),
                           nn.Linear(cfg.critic[-1] * side ** 2, 1), nn.Sigmoid()).to(device)
    weights = [w for m in (ex, ey, dx, dy) for w in m.parameters()]
    adam = torch.optim.Adam(weights, cfg.lr, weight_decay=cfg.decay)
    adam_critic = torch.optim.Adam(critic.parameters(), cfg.lr, weight_decay=cfg.decay)
    patches = Patches(side, cfg.batch, cfg.seed)
    part = len(x) / (len(x) + len(y))                                          # the images count in proportion to their numbers of bands

    def difference():
        with evaluation(ex, ey, dx, dy):
            return (error(x, dx(ey(y))) + error(y, dy(ex(x))))[None] / 2

    def loss(u, v, a, b, weight=1.0):
        return part * (weight * (u - a) ** 2).mean() + (1 - part) * (weight * (v - b) ** 2).mean()

    for step in range(cfg.steps):
        if step in (cfg.steps // 3, 2 * cfg.steps // 3):
            change = difference()
        a, b, c = patches(x, y, change)
        p, q = ex(a), ey(b)                                                    # codes
        ba, ab = dx(q), dy(p)                                                  # translations
        total = (cfg.translation * loss(ba, ab, a, b, 1 - c) + cfg.cycle * loss(dx(ey(ab)), dy(ex(ba)), a, b) + cfg.reconstruction * loss(dx(p), dy(q), a, b)
                 + cfg.adversarial * ((critic(p) ** 2).mean() + ((critic(q) - 1) ** 2).mean()))
        adam.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(weights, 1.0)
        adam.step()
        adam_critic.zero_grad()                                                # the discriminator should give 1 for the codes of x and 0 for those of y
        (((critic(p.detach()) - 1) ** 2).mean() + (critic(q.detach()) ** 2).mean()).backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
        adam_critic.step()
    return finish(crf.smooth(difference()[0].cpu().numpy(), images), pair.shape)
