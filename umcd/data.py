"""Image pairs: the datasets that come with the toolkit, and your own files."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get('UMCD_DATA', Path(__file__).resolve().parents[1] / 'data'))


@dataclass
class Pair:
    """Two co-registered images of the same size.

    type_t1, type_t2: 'sar' for SAR amplitude or intensity, which is log-transformed; 'opt' for everything else (optical images, maps, and SAR
    that is already in decibels)."""
    t1: np.ndarray                             # (H, W) or (H, W, bands), any number of bands, raw values
    t2: np.ndarray
    type_t1: str = 'opt'
    type_t2: str = 'opt'
    gt: np.ndarray | None = None               # (H, W) reference map, if there is one
    valid: np.ndarray | None = None            # (H, W) pixels that count in the scores; None: all
    name: str = ''                             # selects the entry in settings.json
    info: dict = field(default_factory=dict)

    def __post_init__(self):
        for k in ('t1', 't2'):
            x = np.asarray(getattr(self, k))
            x = x[..., None] if x.ndim == 2 else x
            if x.ndim != 3:
                raise ValueError(f'{k} must have the shape (H, W) or (H, W, bands), not {x.shape}')
            if x.dtype.kind == 'f' and not np.isfinite(x).all():
                raise ValueError(f'{k} has NaN or infinite values. Fill them first, for example with the median of the band.')
            setattr(self, k, x)
            if getattr(self, 'type_' + k) not in ('sar', 'opt'):
                raise ValueError(f"type_{k} must be 'sar' or 'opt', not {getattr(self, 'type_' + k)!r}")
        for k in ('t2', 'gt', 'valid'):
            x = getattr(self, k)
            if x is not None and x.shape[:2] != self.shape:
                raise ValueError(f'{k} has {x.shape[0]} x {x.shape[1]} pixels, but t1 has {self.shape[0]} x {self.shape[1]}: the images have to be co-registered')
        for k in ('gt', 'valid'):
            if getattr(self, k) is not None:
                setattr(self, k, np.asarray(getattr(self, k)) > 0)

    @property
    def shape(self):
        return self.t1.shape[:2]


def read_image(path) -> np.ndarray:
    """(H, W, bands) from a GeoTIFF, PNG, JPEG, BMP or .npy file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.lower() == '.npy':
        x = np.load(path, allow_pickle=False)
    elif path.suffix.lower() in ('.tif', '.tiff'):
        import tifffile
        x = tifffile.imread(path)
        if x.ndim == 3 and x.shape[0] < min(x.shape[1:]):                    # bands first
            x = np.moveaxis(x, 0, 2)
    else:
        import cv2
        x = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if x is None:
            raise ValueError(f'cannot read {path}')
        if x.ndim == 3:
            x = x[..., [2, 1, 0, 3][:x.shape[2]]]                            # OpenCV gives blue, green, red
            x = x[..., :3] if x.shape[2] == 4 and (x[..., 3] == x[0, 0, 3]).all() else x          # constant alpha channel
    return x[..., None] if x.ndim == 2 else x


def read(before, after, types=('opt', 'opt'), gt=None) -> Pair:
    """An image pair from your own files. types: 'sar' or 'opt' for each image. gt: reference map, zero is unchanged (optional)."""
    return Pair(read_image(before), read_image(after), *types, gt=None if gt is None else read_image(gt).max(2))


def datasets(root=None) -> list[str]:
    """Names of the folders in root that hold an image pair. root: default data/, or the environment variable UMCD_DATA."""
    root = Path(root or ROOT)
    order = ('shuguang', 'river', 'farmland', 'texas', 'sardinia', 'hanyang', 'toulouse_a', 'toulouse_b', 'aachen', 'bright_congo', 'bright_noto')
    names = {p.parent.name for p in root.glob('*/info.json')}
    return [n for n in order if n in names] + sorted(names - set(order))


def load(name: str, root=None) -> Pair:
    """A dataset by its name. The folder <root>/<name> holds t1.tif, t2.tif, gt.png and info.json, where only "types" is needed:
    {"types": ["sar", "opt"]}. root: as in datasets()."""
    root = Path(root or ROOT)
    f = root / name
    if not (f / 'info.json').exists():
        raise ValueError(f'no dataset {name!r} in {root}. Available: {", ".join(datasets(root)) or "none"}')
    info = json.loads((f / 'info.json').read_text())
    mask = lambda k: read_image(f / k).max(2) if (f / k).exists() else None
    return Pair(read_image(f / 't1.tif'), read_image(f / 't2.tif'), *info['types'], gt=mask('gt.png'), valid=mask('valid.png'), name=name, info=info)


def geotags(path) -> list:
    """The georeference of a GeoTIFF, in the form that tifffile.imwrite takes as extratags; empty for other files."""
    if Path(path).suffix.lower() not in ('.tif', '.tiff'):
        return []
    import tifffile
    with tifffile.TiffFile(path) as f:
        tags = [f.pages[0].tags.get(c) for c in (33550, 33922, 34264, 34735, 34736, 34737)]
    return [(t.code, t.dtype, t.count, t.value, True) for t in tags if t is not None]
