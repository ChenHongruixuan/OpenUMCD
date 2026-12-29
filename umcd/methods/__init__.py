"""The methods. Each is one file with INFO (name, venue, ...), Config (a dataclass with the parameters) and run(pair, cfg), which returns a
dictionary with 'change_map' (H, W, bool) and 'difference' (H, W). A new file in this folder is found automatically."""
from __future__ import annotations

import importlib
import json
import pkgutil
import re
import time
from pathlib import Path

from ..core.images import enlarge, shrink
from ..data import Pair
from ..parallel import limited

SETTINGS = Path(__file__).resolve().parents[1] / 'settings.json'
_order = ('srgcae', 'fdmcd', 'im4cd', 'sccn', 'xnet', 'acenet', 'hpt', 'amdrf', 'fpms', 'cicm', 'naccl', 'm3cd', 'npsg', 'inlpg', 'irgmcs', 'scasc', 'girmrf',
          'vdfhcd', 'sdahcd', 'agscc', 'srf', 'lpem', 'riem', 'cpit', 'aosg', 'gsgm', 'ussd')
_found = [m.name for m in pkgutil.iter_modules(__path__) if not m.name.startswith('_')]
METHODS = [m for m in _order if m in _found] + sorted(set(_found) - set(_order))


def method(name: str):
    """The module of a method; 'IM4CD', 'SR-GCAE' and 'srgcae' are all fine."""
    key = re.sub('[^a-z0-9]', '', name.lower())
    if key not in METHODS:
        raise ValueError(f'no method {name!r}. Available: {", ".join(METHODS)}')
    return importlib.import_module(f'{__name__}.{key}')


def on_gpu(name: str) -> bool:
    """Whether a method can use a GPU: its Config has the parameter 'device'."""
    return 'device' in method(name).Config.__dataclass_fields__


def entry(name: str, dataset: str) -> dict:
    """The settings of a method for a dataset in settings.json; empty if there are none."""
    return json.loads(SETTINGS.read_text()).get(method(name).__name__.rsplit('.', 1)[1], {}).get(dataset, {})


def tuple_of(v):
    return tuple(tuple_of(x) for x in v) if isinstance(v, list) else v


def settings(name: str, dataset: str = '', **changes):
    """Config of a method: the defaults, updated with the settings of the dataset and with the given changes."""
    m = method(name)
    chosen = {k: v for k, v in entry(name, dataset).items() if k != 'reduce'}
    unknown = set(changes) - set(m.Config.__dataclass_fields__)
    if unknown:
        raise ValueError(f'{m.INFO["name"]} has no parameter {", ".join(sorted(unknown))}. Available: {", ".join(m.Config.__dataclass_fields__)}')
    return m.Config(**{**{k: tuple_of(v) for k, v in chosen.items()}, **changes})


def detect(pair, name: str, tuned: bool = True, reduce: int | None = None, **changes) -> dict:
    """Run a method on an image pair. run() of the method gets a Pair with the two images and their types.

    tuned: use the settings of the dataset in settings.json; pairs without an entry get the defaults. Parameters can be given by name, for
    example detect(pair, 'fdmcd', window=9). reduce: factor by which the images are reduced first; None: the value in settings.json, or 1.

    Returns a dictionary with 'change_map' and 'difference' in the size of the images, 'config', 'reduce' and 'seconds'. SR-GCAE and FD-MCD add
    the maps 'local' and 'nonlocal', IM4CD adds 'points' (row, column), 'changed_points' and 'matching', in the size of the reduced images."""
    dataset = pair.name if tuned else ''
    cfg = settings(name, dataset, **changes)
    if reduce is None:
        reduce = entry(name, dataset).get('reduce', 1)
    t = time.perf_counter()
    with limited():
        out = method(name).run(Pair(shrink(pair.t1, reduce), shrink(pair.t2, reduce), pair.type_t1, pair.type_t2), cfg)
    if reduce > 1:
        out = dict(out, change_map=enlarge(out['change_map'], pair.shape, nearest=True) > 0, difference=enlarge(out['difference'], pair.shape))
    return dict(out, config=cfg, reduce=reduce, seconds=time.perf_counter() - t)
