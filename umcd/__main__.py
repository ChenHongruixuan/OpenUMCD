"""Command line:  python -m umcd list | run | benchmark | tune   (add -h for help)"""
from __future__ import annotations

import argparse
import ast
import itertools
import sys
import time
from pathlib import Path


def value(text):
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def assignments(items):
    """['window=9', 'cut=top'] -> {'window': 9, 'cut': 'top'}"""
    bad = [i for i in items if '=' not in i]
    if bad:
        sys.exit(f'expected name=value, got {bad[0]!r}')
    return {k: value(v) for k, v in (i.split('=', 1) for i in items)}


def chosen(name, args):
    """The parameters of --set, and --device for the methods that have it."""
    from umcd.methods import on_gpu
    changes = assignments(getattr(args, 'set', []))
    if args.device and on_gpu(name):
        changes['device'] = args.device
    return changes


def line(s):
    return f"OA {s['OA']:6.2f}   F1 {s['F1']:.4f}   KC {s['KC']:.4f}"


def cmd_list(args):
    import umcd
    from umcd.methods import method, on_gpu
    print('Methods (name in commands, name, paper, idea; GPU: can use one)')
    for m in umcd.METHODS:
        i = method(m).INFO
        print(f"  {m:14}{i['name']:10}{i['venue']:30}{i['idea']}{' (GPU)' if on_gpu(m) else ''}")
    print('\nDatasets (name in commands, size, images, change)')
    for n in umcd.datasets():
        p = umcd.load(n)
        images = f"{p.info.get('t1', p.type_t1)} -> {p.info.get('t2', p.type_t2)}"
        print(f"  {n:14}{p.shape[0]:>5} x {p.shape[1]:<6}{images:58}{p.info.get('event', '')}")


def cmd_run(args):
    import umcd
    from umcd.data import geotags
    from umcd.methods import method, on_gpu
    if len(args.input) == 1:
        pair = umcd.load(args.input[0])
        folder = Path(args.out) / pair.name
    elif len(args.input) == 2:
        pair = umcd.read(*args.input, types=args.types, gt=args.gt)
        folder = Path(args.out)
    else:
        sys.exit('give the name of a dataset, or the image before and the image after')
    import cv2
    folder.mkdir(parents=True, exist_ok=True)
    for m in umcd.METHODS if args.method == 'all' else [args.method]:
        name = method(m).INFO['name']
        if args.device and args.method != 'all' and not on_gpu(m):
            print(f'{name} has no GPU version, it runs on the CPU')
        r = umcd.detect(pair, m, tuned=not args.default, **chosen(m, args))
        key = method(m).__name__.rsplit('.', 1)[1]
        cv2.imwrite(str(folder / f'{key}.png'), 255 * r['change_map'].astype('uint8'))
        tags = geotags(args.input[0]) if len(args.input) == 2 else []
        if tags:
            import tifffile
            tifffile.imwrite(folder / f'{key}.tif', r['change_map'].astype('uint8'), compression='zlib', extratags=tags)
        umcd.overview(pair, r, folder / f'{key}_overview.png')
        text = line(umcd.evaluate(r['change_map'], pair)) if pair.gt is not None else f"{100 * r['change_map'].mean():.1f} % of the pixels changed"
        print(f"{name:9} {pair.name or Path(args.input[0]).stem:14} {text}   {r['seconds']:6.1f} s", flush=True)
    print(f'maps are in {folder}/')


def cmd_benchmark(args):
    import csv

    import umcd
    from umcd.methods import method
    from umcd.parallel import pool
    methods, names = [method(m).__name__.rsplit('.', 1)[1] for m in args.methods or umcd.METHODS], args.datasets or umcd.datasets()
    jobs = [(m, d, chosen(m, args), not args.default) for d in names for m in methods]
    kc, rows = {}, []
    for (m, d, _, _), s in pool(jobs, args.jobs, args.threads):
        kc[m, d] = s['KC']
        rows.append(dict(method=m, dataset=d, **{k: round(v, 4) for k, v in s.items()}))
        print(f"{m:8} {d:14} {line(s)}   {s['seconds']:6.1f} s", flush=True)
    wide = [max(len(d) + 2, 8) for d in names]
    average = lambda m: f'{sum(kc[m, d] for d in names) / len(names):9.3f}' if len(names) > 1 else ''
    print('\nKappa\n' + ' ' * 10 + ''.join(f'{d:>{w}}' for d, w in zip(names, wide)) + ('  average' if len(names) > 1 else ''))
    for m in methods:
        print(f'{m:10}' + ''.join(f'{kc[m, d]:{w}.3f}' for d, w in zip(names, wide)) + average(m))
    if args.out:
        rows.sort(key=lambda r: (names.index(r['dataset']), methods.index(r['method'])))
        with open(args.out, 'w', newline='') as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)


def cmd_tune(args):
    from umcd.parallel import pool
    grid = {k: v if isinstance(v, tuple) else (v,) for k, v in ((k, value(v if ',' not in v else f'({v},)')) for k, v in (g.split('=', 1) for g in args.grid))}
    jobs = [(args.method, args.dataset, {**chosen(args.method, args), **dict(zip(grid, c))}, not args.default) for c in itertools.product(*grid.values())]
    print(f'{len(jobs)} combinations')
    t, found = time.time(), []
    for (_, _, c, _), s in pool(jobs, args.jobs, args.threads):
        found.append((s['KC'], c, s))
    for _, c, s in sorted(found, key=lambda f: -f[0])[:args.top]:
        print(line(s), '  ', ' '.join(f'{k}={v}' for k, v in c.items()))
    print(f'{time.time() - t:.0f} s')


def main(argv=None):
    import umcd
    p = argparse.ArgumentParser(prog='umcd', description='Unsupervised multimodal change detection')
    sub = p.add_subparsers(dest='command', required=True)
    q = sub.add_parser('list', help='show the methods and the datasets')
    q.set_defaults(run=cmd_list)

    run = sub.add_parser('run', help='run a method on a dataset or on your own two images')
    run.add_argument('method', help=f"{', '.join(umcd.METHODS)}, or 'all'")
    run.add_argument('input', nargs='+', help=f"a dataset ({', '.join(umcd.datasets())}), or two files: before after")
    run.add_argument('--types', nargs=2, default=('opt', 'opt'), choices=('sar', 'opt'), metavar=('BEFORE', 'AFTER'), help="'sar' or 'opt' for each of your images")
    run.add_argument('--gt', help='reference map for your own images; zero is unchanged')
    run.add_argument('--set', nargs='+', default=[], metavar='NAME=VALUE', help='change parameters of the method')
    run.add_argument('--default', action='store_true', help='default parameters instead of those chosen for the dataset')
    run.add_argument('--out', default='results', help='folder for the maps (default: results)')
    run.set_defaults(run=cmd_run)

    bench = sub.add_parser('benchmark', help='scores of the methods on the datasets')
    bench.add_argument('--methods', nargs='+')
    bench.add_argument('--datasets', nargs='+')
    bench.add_argument('--default', action='store_true', help='default parameters instead of those chosen for the datasets')
    bench.add_argument('--out', help='write all scores to this CSV file')
    bench.set_defaults(run=cmd_benchmark)

    tune = sub.add_parser('tune', help='try combinations of parameters on a dataset with a reference map')
    tune.add_argument('method', help='name of a method, see umcd list')
    tune.add_argument('dataset', help='name of a dataset, see umcd list')
    tune.add_argument('--grid', nargs='+', required=True, metavar='NAME=V1,V2', help='values of each parameter, for example window=3,7,11 order=1,2')
    tune.add_argument('--top', type=int, default=5, help='how many combinations to print')
    tune.add_argument('--default', action='store_true', help='start from the default parameters instead of those chosen for the dataset')
    tune.set_defaults(run=cmd_tune)
    for q in (bench, tune):
        q.add_argument('--jobs', type=int, default=2, help='runs at the same time (default: 2)')
        q.add_argument('--threads', type=int, default=4, help='threads of each run (default: 4)')
    for q in (run, bench, tune):
        q.add_argument('--device', help="'cpu' or 'cuda', for the methods marked with GPU in umcd list (default: the GPU if PyTorch finds one)")
    args = p.parse_args(argv)
    try:
        args.run(args)
    except (ValueError, FileNotFoundError) as e:
        sys.exit(f'error: {e}')


if __name__ == '__main__':
    main()
