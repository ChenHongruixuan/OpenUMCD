"""Pictures of image pairs and results."""
from __future__ import annotations

import numpy as np

WHITE, RED, BLUE, BLACK, GREY = (255, 255, 255), (214, 69, 65), (64, 121, 191), (24, 24, 24), (120, 120, 120)


def visible(img: np.ndarray, kind: str = 'opt', show=None) -> np.ndarray:
    """(H, W, 3) uint8 picture of an image. 8-bit values are kept. Other data types are scaled to 0 ... 255 with one factor for all bands, SAR
    images on a logarithmic scale.

    show: bands for red, green and blue. Default: the first three bands, or (2, 1, 0) for images with more than three bands."""
    from .core.images import logarithm
    x = np.asarray(img)
    x = x[..., list(show or ((2, 1, 0) if x.shape[2] > 3 else (0, 1, 2) if x.shape[2] == 3 else (0,)))]
    if x.dtype != np.uint8:
        x = logarithm(x, kind)
        lo, hi = np.percentile(x, [0.5, 99.5])
        lo = lo if kind == 'sar' or x.min() < 0 else 0
        x = 255 * np.clip((x - lo) / max(hi - lo, 1e-9), 0, 1)
    return np.broadcast_to(x.astype(np.uint8), (*x.shape[:2], 3)).copy()


def compare(change_map: np.ndarray, pair=None) -> np.ndarray:
    """(H, W, 3) uint8. With a reference: white = change found, red = false alarm, blue = missed, black = unchanged, grey = no reference."""
    cm = np.asarray(change_map) > 0
    out = np.full((*cm.shape, 3), BLACK, np.uint8)
    out[cm] = WHITE
    if pair is not None and pair.gt is not None:
        out[cm & ~pair.gt], out[~cm & pair.gt] = RED, BLUE
        if pair.valid is not None:
            out[~pair.valid] = GREY
    return out


def heat(d: np.ndarray) -> np.ndarray:
    """(H, W, 3) uint8 picture of a difference map; dark: small values."""
    import cv2
    lo, hi = np.percentile(d, [1, 99])
    return cv2.applyColorMap((255 * np.clip((d - lo) / max(hi - lo, 1e-12), 0, 1)).astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1]


def overview(pair, result: dict, path=None, height: int = 512) -> np.ndarray:
    """Before, after, reference (if there is one), difference map and change map side by side; saved to path if given."""
    import cv2
    show = pair.info.get('show', (None, None))
    tiles = [('before', visible(pair.t1, pair.type_t1, show[0])), ('after', visible(pair.t2, pair.type_t2, show[1]))]
    if pair.gt is not None:
        tiles.append(('reference', compare(pair.gt, pair)))
    tiles += [('difference', heat(result['difference'])), ('change map', compare(result['change_map'], pair))]
    h, w = pair.shape
    size = max(int(round(w * height / h)), 1), height
    out = []
    for title, img in tiles:
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA if h > height else cv2.INTER_NEAREST)
        bar = np.full((34, size[0], 3), 255, np.uint8)
        cv2.putText(bar, title, (4, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, BLACK, 1, cv2.LINE_AA)
        out += [np.concatenate([bar, img]), np.full((height + 34, 8, 3), 255, np.uint8)]
    out = np.concatenate(out[:-1], 1)
    if path is not None:
        cv2.imwrite(str(path), out[..., ::-1])
    return out
