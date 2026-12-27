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


def line(s):
    return f"OA {s['OA']:6.2f}   F1 {s['F1']:.4f}   KC {s['KC']:.4f}"


def cmd_list(args):
    import umcd
    from umcd.methods import method
    print('Methods (name in commands, name, paper, idea)')
    for m in umcd.METHODS:
        i = method(m).INFO
        print(f"  {m:14}{i['name']:10}{i['venue']:26}{i['idea']}")
    print('\nDatasets (name in commands, size, images, change)')
    for n in umcd.datasets():
        p = umcd.load(n)
        images = f"{p.info.get('t1', p.type_t1)} -> {p.info.get('t2', p.type_t2)}"
        print(f"  {n:14}{p.shape[0]:>5} x {p.shape[1]:<6}{images:54}{p.info.get('event', '')}")


def cmd_run(args):
    import umcd
    from umcd.data import geotags
    from umcd.methods import method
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
        r = umcd.detect(pair, m, tuned=not args.default, **assignments(args.set))
        name = method(m).INFO['name']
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
    jobs = [(m, d, {}, not args.default) for d in names for m in methods]
    kc, rows = {}, []
    for (m, d, _, _), s in pool(jobs, args.jobs, args.threads):
        kc[m, d] = s['KC']
        rows.append(dict(method=m, dataset=d, **{k: round(v, 4) for k, v in s.items()}))
        print(f"{m:8} {d:14} {line(s)}   {s['seconds']:6.1f} s", flush=True)
    print('\nKappa\n' + ' ' * 14 + ''.join(f'{m:>9}' for m in methods))
    for d in names:
        print(f'{d:14}' + ''.join(f'{kc[m, d]:9.3f}' for m in methods))
    if len(names) > 1:
        print(f"{'average':14}" + ''.join(f'{sum(kc[m, d] for d in names) / len(names):9.3f}' for m in methods))
    if args.out:
        rows.sort(key=lambda r: (names.index(r['dataset']), methods.index(r['method'])))
        with open(args.out, 'w', newline='') as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)


def cmd_tune(args):
    from umcd.parallel import pool
    grid = {k: v if isinstance(v, tuple) else (v,) for k, v in ((k, value(v if ',' not in v else f'({v},)')) for k, v in (g.split('=', 1) for g in args.grid))}
    jobs = [(args.method, args.dataset, dict(zip(grid, c)), not args.default) for c in itertools.product(*grid.values())]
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

    q = sub.add_parser('run', help='run a method on a dataset or on your own two images')
    q.add_argument('method', help=f"{', '.join(umcd.METHODS)}, or 'all'")
    q.add_argument('input', nargs='+', help=f"a dataset ({', '.join(umcd.datasets())}), or two files: before after")
    q.add_argument('--types', nargs=2, default=('opt', 'opt'), choices=('sar', 'opt'), metavar=('BEFORE', 'AFTER'), help="'sar' or 'opt' for each of your images")
    q.add_argument('--gt', help='reference map for your own images; zero is unchanged')
    q.add_argument('--set', nargs='+', default=[], metavar='NAME=VALUE', help='change parameters of the method')
    q.add_argument('--default', action='store_true', help='default parameters instead of those chosen for the dataset')
    q.add_argument('--out', default='results', help='folder for the maps (default: results)')
    q.set_defaults(run=cmd_run)

    q = sub.add_parser('benchmark', help='scores of the methods on the datasets')
    q.add_argument('--methods', nargs='+')
    q.add_argument('--datasets', nargs='+')
    q.add_argument('--default', action='store_true', help='default parameters instead of those chosen for the datasets')
    q.add_argument('--out', help='write all scores to this CSV file')
    q.set_defaults(run=cmd_benchmark)

    r = sub.add_parser('tune', help='try combinations of parameters on a dataset with a reference map')
    r.add_argument('method', help='name of a method, see umcd list')
    r.add_argument('dataset', help='name of a dataset, see umcd list')
    r.add_argument('--grid', nargs='+', required=True, metavar='NAME=V1,V2', help='values of each parameter, for example window=3,7,11 order=1,2')
    r.add_argument('--top', type=int, default=5, help='how many combinations to print')
    r.add_argument('--default', action='store_true', help='start from the default parameters instead of those chosen for the dataset')
    r.set_defaults(run=cmd_tune)
    for s in (q, r):
        s.add_argument('--jobs', type=int, default=2, help='runs at the same time (default: 2)')
        s.add_argument('--threads', type=int, default=4, help='threads of each run (default: 4)')
    args = p.parse_args(argv)
    try:
        args.run(args)
    except (ValueError, FileNotFoundError) as e:
        sys.exit(f'error: {e}')


if __name__ == '__main__':
    main()
