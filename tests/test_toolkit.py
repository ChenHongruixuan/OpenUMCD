"""python -m pytest          (a few minutes)"""
import csv
import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import umcd
from umcd import methods
from umcd.core import regression
from umcd.core.graphcut import quadratic, two_labels

ROOT = Path(__file__).resolve().parents[1]
FAST = dict(srgcae=dict(scales=(300,), steps=100), fdmcd=dict(scales=(300,), window=5, modes=30), im4cd=dict(points=400, template=33, radius=6, superpixels=400),
            sccn=dict(restore=300, couple=200, rounds=3, lr_couple=3e-3), xnet=dict(training='short', steps=60, layers=(50, 20)),
            acenet=dict(training='short', steps=60, layers=(50, 20)),
            hpt=dict(patch=10), amdrf=dict(patch=10, trees=16), fpms=dict(min_region=50), naccl=dict(knn=10), m3cd=dict(sweeps=300), npsg=dict(search=30),
            inlpg=dict(patches=5000), aosg=dict(patches=2500), ussd=dict(blocks=20),
            **{m: dict(superpixels=900) for m in ('irgmcs', 'scasc', 'girmrf', 'vdfhcd', 'sdahcd', 'agscc', 'srf', 'lpem', 'riem', 'cpit')})


def fields_of(levels, noise=6, H=240, W=300):
    """Fields seen by an optical and a SAR sensor; two areas get new and smaller fields. levels: brightness of the five kinds of fields for SAR,
    noise: of the optical image."""
    rng = np.random.default_rng(3)
    y, x = np.mgrid[:H, :W]

    def fields(n):
        c = rng.uniform((0, 0), (H, W), (n, 2))
        return rng.integers(0, 5, n)[np.argmin((y[..., None] - c[:, 0]) ** 2 + (x[..., None] - c[:, 1]) ** 2, 2)]
    before, other = fields(110), fields(360)
    gt = np.zeros((H, W), bool)
    gt[30:90, 40:110] = gt[140:210, 190:250] = True
    after = np.where(gt, other, before)
    optical = np.array([[60, 90, 50], [150, 140, 120], [30, 40, 70], [200, 190, 180], [100, 130, 60]])[before] + rng.normal(0, noise, (H, W, 3))
    sar = np.array(levels)[after] * rng.gamma(12, 1 / 12, (H, W))
    return umcd.Pair(np.clip(optical, 0, 255).astype(np.uint8), sar.astype(np.float32), 'opt', 'sar', gt=gt)


@pytest.fixture(scope='module')
def scene():
    return fields_of([90, 30, 8, 160, 60])


@pytest.fixture(scope='module')
def similar():
    """What is bright for one sensor is bright for the other one."""
    return fields_of([70, 140, 50, 190, 100])


@pytest.mark.parametrize('name', umcd.METHODS)
def test_method(scene, similar, name):
    scene, limit = (similar, 0.7) if name in ('cicm', 'naccl', 'm3cd') else (scene, 0.8 if name == 'ussd' else 0.85)
    before = scene.t1.copy(), scene.t2.copy()
    r = umcd.detect(scene, name, **FAST.get(name, {}))
    assert r['change_map'].shape == scene.shape and r['change_map'].dtype == bool
    assert r['difference'].shape == scene.shape and np.isfinite(r['difference']).all()
    assert np.array_equal(scene.t1, before[0]) and np.array_equal(scene.t2, before[1])               # the input is not modified
    assert umcd.auc(r['difference'], scene) > limit and umcd.evaluate(r['change_map'], scene)['KC'] > 0.35
    r = umcd.detect(scene, name, reduce=2, **{**FAST.get(name, {}), **({'template': 25} if name == 'im4cd' else {})})
    assert r['change_map'].shape == r['difference'].shape == scene.shape and r['change_map'].dtype == bool and r['reduce'] == 2
    assert umcd.auc(r['difference'], scene) > 0.8


@pytest.mark.parametrize('name', ['irgmcs', 'scasc', 'girmrf', 'vdfhcd', 'sdahcd', 'srf', 'lpem', 'riem', 'cpit', 'aosg', 'gsgm', 'ussd'])
def test_map(name):
    """A map with a few plain colours instead of the optical image: many superpixels and patches look exactly the same."""
    p = fields_of([90, 30, 8, 160, 60], noise=0)
    r = umcd.detect(p, name, **FAST.get(name, {}))
    assert np.isfinite(r['difference']).all() and umcd.auc(r['difference'], p) > 0.8


@pytest.mark.parametrize('option', [dict(outline='first'), dict(outline='second'), dict(background=0.5), dict(features='grey+strength'), dict(cut='otsu')])
def test_im4cd_options(scene, option):
    r = umcd.detect(scene, 'im4cd', **FAST['im4cd'], **option)
    assert umcd.auc(r['difference'], scene) > 0.85 and len(r['points']) == len(r['changed_points']) and r['matching']['scale'] == 1


@pytest.mark.parametrize('name', [m for m in umcd.METHODS if methods.on_gpu(m)])
def test_device(scene, name):
    import torch
    if torch.cuda.is_available():
        assert umcd.auc(umcd.detect(scene, name, device='cuda', **FAST[name])['difference'], scene) > 0.85
    else:
        with pytest.raises(ValueError, match='no GPU'):
            umcd.detect(scene, name, device='cuda')


def test_training():
    """X-Net and ACE-Net: the training depends on the device; single values can be given."""
    import torch
    from umcd.core.networks import TRAINING, schedule
    for m, (device, kind) in itertools.product(('xnet', 'acenet'), (('cpu', 'short'), ('cuda', 'full'))):
        values = lambda **kw: {k: getattr(schedule(umcd.settings(m, **kw), torch.device(device)), k) for k in TRAINING[kind]}
        assert values() == TRAINING[kind] and values(training='full') == TRAINING['full'] and values(steps=7) == {**TRAINING[kind], 'steps': 7}
        with pytest.raises(ValueError, match='training'):
            values(training='long')


@pytest.mark.parametrize('name', ['xnet', 'acenet'])
def test_small_image(scene, name):
    """The patches of the training are not larger than the images."""
    small = umcd.Pair(scene.t1[:60, :80], scene.t2[:60, :80], 'opt', 'sar')
    r = umcd.detect(small, name, training='full', steps=2, layers=(4, 4), device='cpu')
    assert r['change_map'].shape == (60, 80) and np.isfinite(r['difference']).all()


def test_input_of_the_methods(scene, monkeypatch):
    """run() of a method gets a Pair with the two images, reduced if asked for, and their types."""
    received = []

    def run(pair, cfg):
        received.append((pair.shape, pair.type_t1, pair.type_t2, pair.gt, pair.valid, pair.name))
        return dict(change_map=np.zeros(pair.shape, bool), difference=np.zeros(pair.shape))
    for m, reduce in itertools.product(umcd.METHODS, (1, 2)):
        monkeypatch.setattr(methods.method(m), 'run', run)
        umcd.detect(scene, m, reduce=reduce)
    assert received == [((240, 300), 'opt', 'sar', None, None, ''), ((120, 150), 'opt', 'sar', None, None, '')] * len(umcd.METHODS)


def test_threads(scene, monkeypatch):
    import cv2
    import numba
    import torch
    now = lambda: (numba.get_num_threads(), torch.get_num_threads(), cv2.getNumThreads())
    before, inside = now(), []
    module = methods.method('scasc')
    monkeypatch.setattr(module, 'run', lambda pair, cfg: inside.append(now()) or dict(change_map=scene.gt, difference=scene.gt))
    umcd.detect(scene, 'scasc')
    assert max(inside[0]) <= umcd.parallel.THREADS and now() == before
    with umcd.parallel.limited(1):
        assert now() == (1, 1, 1)
    assert now() == before


def test_info():
    for m in umcd.METHODS:
        assert {'name', 'venue', 'doi', 'idea'} <= set(methods.method(m).INFO)
    assert methods.method('SR-GCAE') is methods.method('srgcae')
    with pytest.raises(ValueError, match='Available'):
        methods.method('nothing')
    with pytest.raises(ValueError, match='no parameter'):
        umcd.settings('fdmcd', windw=3)


def test_settings():
    """Every entry of settings.json fits the method and the datasets."""
    entries = json.loads(methods.SETTINGS.read_text())
    assert set(entries) <= set(umcd.METHODS)
    for m, sets in entries.items():
        assert set(sets) <= set(umcd.datasets())
        for d in sets:
            umcd.settings(m, d)
            assert methods.entry(m, d).get('reduce', 1) >= 1
    assert umcd.settings('fdmcd') == methods.method('fdmcd').Config()
    assert umcd.settings('fdmcd', 'river', order=3).order == 3


@pytest.mark.parametrize('name', umcd.datasets())
def test_dataset(name):
    p = umcd.load(name)
    assert p.t1.shape[:2] == p.t2.shape[:2] == p.gt.shape and p.name == name
    changed = p.gt if p.valid is None else p.gt[p.valid]
    assert 100 * changed.mean() == pytest.approx(p.info['changed_percent'], abs=0.01)
    assert {'t1', 't2', 'dates', 'place', 'event', 'source', 'licence'} <= set(p.info)
    assert umcd.evaluate(p.gt, p)['KC'] == 1


def test_files(tmp_path):
    import cv2
    import tifffile
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 255, (60, 80, 5), np.uint8), rng.integers(0, 255, (60, 80, 3), np.uint8)
    tifffile.imwrite(tmp_path / 'last.tif', a, planarconfig='contig')
    tifffile.imwrite(tmp_path / 'first.tif', np.moveaxis(a, 2, 0), planarconfig='separate')
    np.save(tmp_path / 'a.npy', a)
    cv2.imwrite(str(tmp_path / 'b.png'), b[..., ::-1])
    cv2.imwrite(str(tmp_path / 'gt.png'), 255 * (b[..., 0] > 100).astype(np.uint8))
    for f in ('last.tif', 'first.tif', 'a.npy'):
        p = umcd.read(tmp_path / f, tmp_path / 'b.png', types=('sar', 'opt'), gt=tmp_path / 'gt.png')
        assert np.array_equal(p.t1, a) and np.array_equal(p.t2, b) and np.array_equal(p.gt, b[..., 0] > 100) and p.type_t1 == 'sar'
    with pytest.raises(ValueError, match='co-registered'):
        umcd.Pair(a, b[:-1])
    with pytest.raises(ValueError, match='NaN'):
        umcd.Pair(np.full((9, 9), np.nan), np.zeros((9, 9)))
    with pytest.raises(ValueError, match="'sar' or 'opt'"):
        umcd.Pair(a, b, 'radar')
    with pytest.raises(FileNotFoundError):
        umcd.read(tmp_path / 'missing.tif', tmp_path / 'b.png')


def test_pictures():
    """8-bit values are kept, other data types are scaled with one factor for all bands; the bands can be chosen."""
    from umcd.plot import visible
    x = np.random.default_rng(0).integers(60, 120, (50, 60, 5)).astype(np.uint16) * np.arange(1, 6, dtype=np.uint16)
    for v, bands in ((visible(x), [2, 1, 0]), (visible(x, show=(4, 3, 2)), [4, 3, 2])):                # the default order is blue, green, red
        assert v.shape == (50, 60, 3) and v.dtype == np.uint8 and v.max() == 255
        assert np.abs(v / v.max() - np.minimum(x[..., bands] / np.percentile(x[..., bands], 99.5), 1)).max() < 0.01
    y = x[..., :3].astype(np.uint8)
    assert np.array_equal(visible(y), y) and np.array_equal(visible(y, show=(2, 1, 0)), y[..., ::-1])
    assert np.array_equal(visible(y[..., :1], 'sar'), np.repeat(y[..., :1], 3, 2))
    z = 10.0 ** np.random.default_rng(0).uniform(0, 4, (50, 60, 1))
    assert abs(np.median(visible(z, 'sar')) - 127) < 15 and np.median(visible(z)) < 20                # SAR: logarithm
    for n in umcd.datasets():
        p = umcd.load(n)
        for img, show in zip((p.t1, p.t2), p.info.get('show', (None, None))):
            assert show is None or len(show) == 3 and max(show) < img.shape[2]


def test_transparent_png(tmp_path):
    """A constant alpha channel is dropped, a fourth band is kept."""
    import cv2
    x = np.random.default_rng(0).integers(0, 255, (20, 30, 4), np.uint8)
    cv2.imwrite(str(tmp_path / 'four.png'), x[..., [2, 1, 0, 3]])
    assert np.array_equal(umcd.data.read_image(tmp_path / 'four.png'), x)
    x[..., 3] = 255
    cv2.imwrite(str(tmp_path / 'alpha.png'), x[..., [2, 1, 0, 3]])
    assert np.array_equal(umcd.data.read_image(tmp_path / 'alpha.png'), x[..., :3])


def test_readme_lists_every_method():
    rows = {r.split('|')[1].strip(' *').replace('\u2011', '-'): r for r in (ROOT / 'README.md').read_text().splitlines() if r.startswith('|') and 'https://doi.org/' in r}
    for m in umcd.METHODS:
        i = methods.method(m).INFO
        assert i['doi'] in rows[i['name']] and i['venue'] in rows[i['name']] and i.get('code', '') in rows[i['name']]


def test_many_bands(scene):
    """Images with more than four bands."""
    from umcd.core.images import shrink
    x = np.random.default_rng(0).uniform(0, 1, (240, 300, 7)).astype(np.float32)
    assert np.allclose(shrink(x, 4), x.reshape(60, 4, 75, 4, 7).mean((1, 3)), atol=1e-5)
    assert shrink((255 * x).astype(np.uint8), 7).shape == (34, 42, 7)
    p = umcd.Pair(np.concatenate([scene.t1] * 3, 2), np.repeat(scene.t2, 6, 2), 'opt', 'sar', gt=scene.gt)
    assert umcd.auc(umcd.detect(p, 'fdmcd', reduce=2, **FAST['fdmcd'])['difference'], p) > 0.85


def test_new_method_and_dataset(tmp_path):
    """The example in the README: a file in umcd/methods and a folder in data are all that is needed."""
    import shutil
    import tifffile
    shutil.copytree(ROOT / 'umcd', tmp_path / 'umcd', ignore=shutil.ignore_patterns('__pycache__'))
    code = (ROOT / 'README.md').read_text().split('from dataclasses import dataclass')[1].split('```')[0]
    (tmp_path / 'umcd/methods/mymethod.py').write_text('from dataclasses import dataclass' + code)
    (tmp_path / 'data/mydata').mkdir(parents=True)
    for k in ('t1', 't2'):
        tifffile.imwrite(tmp_path / f'data/mydata/{k}.tif', getattr(umcd.load('river'), k)[..., 0])
    (tmp_path / 'data/mydata/info.json').write_text('{"types": ["sar", "opt"]}')
    r = subprocess.run([sys.executable, '-m', 'umcd', 'run', 'MyMethod', 'mydata'], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0 and '% of the pixels changed' in r.stdout, r.stderr
    assert (tmp_path / 'results/mydata/mymethod.png').exists()


def test_scores():
    gt = np.zeros((10, 10), bool)
    gt[:2] = True                                                                                    # 20 changed pixels
    cm = np.zeros((10, 10), bool)
    cm[1:3] = True                                                                                   # 10 hits, 10 false alarms, 10 missed
    p = umcd.Pair(gt * 1, gt * 1, gt=gt)
    s = umcd.evaluate(cm, p)
    assert s['OA'] == 80 and s['F1'] == 0.5 and s['KC'] == pytest.approx((0.8 - 0.68) / 0.32) and s['precision'] == s['recall'] == 0.5
    valid = np.ones((10, 10), bool)
    valid[2] = False                                                                                 # the false alarms do not count
    assert umcd.evaluate(cm, umcd.Pair(gt * 1, gt * 1, gt=gt, valid=valid))['precision'] == 1
    assert umcd.auc(gt + 0.0, p) == 1 and umcd.auc(np.zeros((10, 10)), p) == 0.5


def test_graph_cut():
    """Against all labelings of small graphs."""
    rng = np.random.default_rng(0)
    for _ in range(20):
        c0, c1, w = rng.normal(size=8), rng.normal(size=8), rng.uniform(0, 1, 14)
        e = np.array([rng.choice(8, 2, replace=False) for _ in range(14)])
        cost = lambda z: np.where(z, c1, c0).sum() + w[z[e[:, 0]] != z[e[:, 1]]].sum()
        best = min(cost(np.array(z)) for z in itertools.product((False, True), repeat=8))
        assert cost(two_labels(c0, c1, e, w)) == pytest.approx(best, abs=1e-6)


def test_quadratic():
    """Exact without positive products, never worse than the start with them."""
    rng = np.random.default_rng(1)
    for k in range(20):
        u, p, start = rng.normal(size=9), rng.normal(size=20), rng.random(9) < 0.5
        e = np.array([rng.choice(9, 2, replace=False) for _ in range(20)])
        cost = lambda x: u[x].sum() + p[x[e[:, 0]] & x[e[:, 1]]].sum()
        if k % 2:
            p = -np.abs(p)
        best = min(cost(np.array(z)) for z in itertools.product((False, True), repeat=9))
        found = cost(quadratic(u, e, p, start))
        assert found == pytest.approx(best, abs=1e-6) if k % 2 else best - 1e-9 <= found <= cost(start) + 1e-9


def test_training_pixels(scene):
    """HPT and AMD-RF learn from the pixels whose surroundings differ least between the images; few of them have changed."""
    cfg, seen = methods.method('hpt').Config(patch=10, share=0.1), []

    def predict(u, v, idx):
        seen.append(idx)
        return v
    regression.compare(scene, cfg, predict)
    assert len(seen) == 2 and np.array_equal(*seen) and len(np.unique(seen[0])) == int(0.1 * scene.gt.size)
    assert scene.gt.ravel()[seen[0]].mean() < scene.gt.mean() / 4


def test_random_field(scene):
    """The bilateral filter against plain sums, and the effect of the field on a noisy difference map."""
    from umcd.core import crf
    rng, width = np.random.default_rng(0), 0.5
    a, v = rng.uniform(-1, 1, (2, 20, 24)).astype(np.float32), rng.normal(size=(20, 24)).astype(np.float32)
    place = np.exp(-0.5 * (np.arange(7) / 3) ** 2).astype(np.float32)                                # a window of 13 x 13 pixels
    weight = np.pad(place, (0, 24))
    y, x = np.mgrid[:20, :24]
    near = weight[abs(y[..., None, None] - y)] * weight[abs(x[..., None, None] - x)]
    alike = np.exp(-((a[:, :, :, None, None] - a[:, None, None]) ** 2).sum(0) / (2 * width ** 2))
    exact = (near * alike * v).sum((2, 3))
    assert np.abs(crf._filter(a, v, place, np.float32(1 / (512 * width ** 2))) - exact).max() < 0.03 * np.abs(exact).max()
    d = np.clip(0.3 + 0.4 * scene.gt + rng.normal(0, 0.2, scene.shape), 0, 1)
    p = crf.smooth(d, [scene.t1, scene.t2])
    assert 0 <= p.min() and p.max() <= 1 and umcd.evaluate(p > 0.5, scene)['KC'] > max(umcd.evaluate(d > 0.5, scene)['KC'] + 0.1, 0.9)


def test_clusters(scene):
    """PCA and k-means, and fuzzy c-means with the filter that uses the neighbours."""
    from umcd.core.threshold import pca_kmeans
    from umcd.methods.hpt import fused, memberships
    d = (0.2 + 0.5 * scene.gt + np.random.default_rng(0).normal(0, 0.2, scene.shape)).astype(np.float32)
    maps = [d > 0.45, pca_kmeans(d, 3), pca_kmeans(d, 5), fused(memberships(d), 5, 0.9)]
    scores = [umcd.evaluate(m, scene)['KC'] for m in maps]
    assert min(scores[1:]) > max(scores[0] + 0.1, 0.85)
    assert not pca_kmeans(np.zeros((30, 30), np.float32), 3).any()


def cli(*args):
    r = subprocess.run([sys.executable, '-m', 'umcd', *map(str, args)], cwd=ROOT, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def test_command_list():
    code, text = cli('list')
    assert code == 0 and 'SR-GCAE' in text and 'shuguang' in text
    code, text = cli('run', 'fdmcd', 'nowhere')
    assert code == 1 and 'no dataset' in text and 'Traceback' not in text


def test_command_run(tmp_path):
    code, text = cli('run', 'fdmcd', 'farmland', '--device', 'cpu', '--out', tmp_path)
    assert code == 0 and 'KC' in text and 'no GPU version' in text
    assert (tmp_path / 'farmland/fdmcd.png').exists() and (tmp_path / 'farmland/fdmcd_overview.png').exists()


def test_command_own_images(tmp_path, scene):
    import tifffile
    geo = [(33550, 'd', 3, (10.0, 10.0, 0.0), True), (33922, 'd', 6, (0.0, 0.0, 0.0, 5e5, 4e6, 0.0), True)]
    tifffile.imwrite(tmp_path / 'a.tif', scene.t1, extratags=geo)
    np.save(tmp_path / 'b.npy', scene.t2)
    code, text = cli('run', 'fdmcd', tmp_path / 'a.tif', tmp_path / 'b.npy', '--types', 'opt', 'sar', '--set', 'window=5', '--out', tmp_path / 'own')
    assert code == 0 and '% of the pixels changed' in text
    with tifffile.TiffFile(tmp_path / 'own/fdmcd.tif') as f:                                         # the change map keeps the georeference
        assert f.pages[0].tags[33922].value == geo[1][3] and f.pages[0].shape == scene.shape


def test_command_tune():
    code, text = cli('tune', 'fdmcd', 'farmland', '--grid', 'window=3,5', 'classes=2', '--threads', 1)
    assert code == 0 and '2 combinations' in text and 'window=5' in text


def test_command_benchmark():
    code, text = cli('benchmark', '--methods', 'srgcae', 'fdmcd', '--datasets', 'farmland', '--device', 'cpu')
    assert code == 0 and text.count('farmland') == 3


@pytest.mark.parametrize('dataset', ['river', 'farmland'])
@pytest.mark.parametrize('name', ['fdmcd', 'im4cd', 'agscc', 'irgmcs', 'npsg', 'fpms', 'sdahcd', 'lpem', 'riem', 'aosg', 'gsgm', 'ussd'])
def test_benchmark(name, dataset):
    """The scores in docs/benchmark.csv, on the two smallest datasets."""
    rows = {(r['method'], r['dataset']): float(r['KC']) for r in csv.DictReader((ROOT / 'docs/benchmark.csv').open())}
    p = umcd.load(dataset)
    assert umcd.evaluate(umcd.detect(p, name)['change_map'], p)['KC'] == pytest.approx(rows[name, dataset], abs=0.02)
