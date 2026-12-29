"""SR-GCAE: structural relationship graph representation learning (Chen et al., IEEE TGRS 60, 2022).

Pixels that look alike before a change should still look alike after it, whatever the sensors are. Every object of a co-segmentation
becomes a graph of its pixels, and a graph convolutional autoencoder that both images share learns representations of these graphs.

  1. segment both images together, at several scales
  2. align the two images linearly, so that both have the same channels, signs and scales
  3. local difference: train with the edge loss, compare the representations of every object between the images
  4. nonlocal difference: train with the vertex loss; objects that are similar in one image should be similar in the other one
  5. fuse both maps, weighted by their variance; Otsu threshold; closing and opening"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.align import align
from ..core.images import prepare
from ..core.networks import device_of
from ..core.segment import Objects, slic, stack_pair
from ..core.threshold import binarise
from ..parallel import limited

INFO = dict(name='SR-GCAE', venue='IEEE TGRS 2022', doi='10.1109/TGRS.2022.3229027', idea='graph autoencoder; local and nonlocal structural relationships')


@dataclass
class Config:
    scales: tuple = (500, 1500, 4500)   # approximate numbers of objects
    align: str = 'both'                 # 'cca', 'band' or 'both', see core/align.py
    classes: int = 0                    # Otsu classes, the top one is 'changed'; 0: 2 or 3, chosen automatically
    close: float = 0.0                  # diameter of the disc of the closing, times the diameter of a median object
    open: float = 0.75                  # the same for the opening by reconstruction
    vertices: int = 32                  # pixels drawn per object
    hidden: int = 16                    # channels of the first layer; the second one has twice as many
    steps: int = 300                    # training steps
    batch: int = 32                     # objects per step
    lr: float = 1e-2                    # learning rate
    dropout: float = 0.5                # in the vertex branch
    vertex_term: float = 1.0            # weight of the vertex reconstruction in the edge branch
    band_edge: float = 1.0              # bandwidth of the affinities in the edge branch, in standard deviations of the aligned images
    band_vertex: float = 1.0            # the same in the vertex branch, times the median distance inside objects
    k: float = 1.0                      # number of similar objects, times sqrt(number of objects)
    seg_smooth: float = 1.0             # smoothing before the segmentation (pixels)
    compactness: float = 0.3            # of the objects
    keep: float = 0.8                   # share of the area used to estimate the alignment
    device: str = 'auto'                # 'cpu', 'cuda', or 'auto': the GPU if PyTorch finds one
    seed: int = 0                       # of the random numbers


def network(cx, cy, hidden, decode, dropout):
    """Two graph convolutional layers that both images share. With different numbers of bands, the first layer and the vertex decoder are
    separate."""
    import torch
    from torch import nn

    class GraphLinear(nn.Linear):
        def __init__(self, i, o):
            super().__init__(i, o)
            nn.init.uniform_(self.weight, -o ** -0.5, o ** -0.5)
            nn.init.uniform_(self.bias, -o ** -0.5, o ** -0.5)

    class SRGCAE(nn.Module):
        def __init__(self):
            super().__init__()
            inputs = [cx] + ([cy] if cy != cx else [])
            self.first = nn.ModuleList([GraphLinear(c, hidden) for c in inputs])
            self.second = GraphLinear(hidden, 2 * hidden)
            self.dec = nn.ModuleList([GraphLinear(2 * hidden, c) for c in inputs]) if decode else None
            self.drop = nn.Dropout(dropout)

        def encode(self, ax, adj, m):                                        # ax = A X, computed once
            return torch.sigmoid(self.second(adj @ torch.sigmoid(self.first[m if len(self.first) > 1 else 0](ax))))

        def decode(self, h, adj, m):
            return self.dec[m if len(self.dec) > 1 else 0](adj @ self.drop(h))
    return SRGCAE()


def sqdist(x):
    n = (x * x).sum(-1)
    return (n[..., :, None] + n[..., None, :] - 2 * x @ x.transpose(-1, -2)).clamp_min_(0)


def graph(x, band):
    """Affinities between the pixels of every object, and the normalised adjacency matrix."""
    import torch
    a = torch.exp(-sqdist(x) / band ** 2)
    r = a.sum(-1).rsqrt()
    return a, a * r[..., :, None] * r[..., None, :]


def inner_distance(x, gen, n=512):
    """Median distance between two pixels of the same object."""
    import torch
    s = x[torch.randperm(len(x), generator=gen)[:n]]
    d = sqdist(s).sqrt()
    iu = torch.triu_indices(s.shape[1], s.shape[1], 1)
    return max(float(d[:, iu[0], iu[1]].median()), 1e-3)


def learn(xs, bands, target, cfg):
    """xs: two (M, V, C) tensors with the pixels of M objects. Returns their representations (M, V, 2 * hidden)."""
    import torch
    gen = torch.Generator().manual_seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    m = len(xs[0])
    decode = target == 'vertex' or cfg.vertex_term > 0
    net = network(xs[0].shape[2], xs[1].shape[2], cfg.hidden, decode, cfg.dropout if target == 'vertex' else 0.0).to(xs[0].device)
    if target == 'edge':                                                     # initial representations with a norm of about 1
        with torch.no_grad():
            net.second.bias.fill_(float(torch.logit(torch.tensor((2 * cfg.hidden) ** -0.5))))
            net.first[0].weight.mul_(4)
            net.second.weight.mul_(2)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=1e-6)
    data = []
    for x, band in zip(xs, bands):
        g = [graph(x[i:i + 512], band) for i in range(0, m, 512)]
        a, n = torch.cat([t[0] for t in g]), torch.cat([t[1] for t in g])
        data.append((x, n @ x, n, a))
    for _ in range(cfg.steps):
        i = torch.randint(0, m, (cfg.batch,), generator=gen)
        loss = 0.0
        for q, (x, y, n, a) in enumerate(data):
            h = net.encode(y[i], n[i], q)
            if target == 'edge':
                loss = loss + ((h @ h.transpose(1, 2) - a[i]) ** 2).mean()
            if decode:
                w = 1.0 if target == 'vertex' else cfg.vertex_term
                loss = loss + w * ((net.decode(h, n[i], q) - x[i]) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        return [torch.cat([net.encode(y[i:i + 512], n[i:i + 512], q) for i in range(0, m, 512)]) for q, (_, y, n, _) in enumerate(data)]


def nonlocal_difference(fx, fy, k):
    """The k objects most similar to an object in one image should also be similar to it in the other one: compare, inside one image, the
    distances to its own neighbours and to the neighbours found in the other image."""
    k = min(k, len(fx) - 2)
    d = [np.sqrt(np.maximum(sqdist(f).numpy(), 0)) for f in (fx, fy)]
    nb = []
    for q in d:
        e = q.copy()
        np.fill_diagonal(e, np.inf)
        nb.append(np.argpartition(e, k, 1)[:, :k])
    out = []
    for j, q in enumerate(d):
        own, other = (np.take_along_axis(q, nb[t], 1).mean(1) for t in (j, 1 - j))
        out.append(np.abs(other - own))
    return out[0] / max(out[0].mean(), 1e-12) + out[1] / max(out[1].mean(), 1e-12)


def fuse(d1, d2, clip=99.9):
    """Sum of two difference maps, scaled to [0, 1] and weighted by their variance."""
    out = []
    for d in (d1, d2):
        lo, hi = float(d.min()), float(np.percentile(d, clip))
        out.append(np.clip((d - lo) / max(hi - lo, 1e-12), 0, 1))
    v1, v2 = float(out[0].var()), float(out[1].var())
    return (v1 * out[0] + v2 * out[1]) / max(v1 + v2, 1e-12)


def run(pair, cfg: Config = Config()) -> dict:
    import torch
    x, y = prepare(pair.t1, pair.type_t1), prepare(pair.t2, pair.type_t2)
    stack = stack_pair(x, y, cfg.seg_smooth)
    objs = [Objects(slic(stack, n, cfg.compactness)) for n in cfg.scales]
    xa, ya = align(x, y, objs[len(objs) // 2], cfg.keep, cfg.align)
    rng, gen, device = np.random.default_rng(cfg.seed), torch.Generator().manual_seed(cfg.seed), device_of(cfg.device)
    idx = np.concatenate([o.sample(cfg.vertices, rng) for o in objs])
    pixels = lambda img: torch.from_numpy(img.reshape(-1, img.shape[2])[idx]).to(device)

    with limited(1):                                                         # the batches are small
        f, g = learn((pixels(xa), pixels(ya)), (cfg.band_edge, cfg.band_edge), 'edge', cfg)
        d_local = (f - g).abs().sum(2).mean(1).cpu().numpy()
        xs = pixels(x), pixels(y)
        f, g = (h.mean(1).cpu() for h in learn(xs, [cfg.band_vertex * inner_distance(v, gen) for v in xs], 'vertex', cfg))
    end = np.cumsum([0] + [o.n for o in objs])
    parts = list(zip(objs, end[:-1], end[1:]))
    local = sum(o.paint(d_local[a:b]) for o, a, b in parts) / len(objs)
    d_nonlocal = [nonlocal_difference(f[a:b], g[a:b], int(round(cfg.k * np.sqrt(b - a)))) for _, a, b in parts]
    nonlocal_ = sum(o.paint(d) for o, d in zip(objs, d_nonlocal)) / len(objs)

    di = fuse(local, nonlocal_)
    size = float(np.sqrt(np.median(objs[len(objs) // 2].size)))
    return {'change_map': binarise(di, size, cfg), 'difference': di, 'local': local, 'nonlocal': nonlocal_}
