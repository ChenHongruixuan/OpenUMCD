"""Parallel runs, one process each."""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context


def score(job):
    """job: (method, dataset, parameters, tuned). Returns the job and its scores."""
    import umcd
    method, dataset, changes, tuned = job
    pair = umcd.load(dataset)
    r = umcd.detect(pair, method, tuned=tuned, **changes)
    return job, dict(umcd.evaluate(r['change_map'], pair), seconds=r['seconds'])


def pool(jobs, workers: int, threads: int):
    """Yields the results of score() in the order in which they finish. threads: per process."""
    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[v] = str(threads)                                           # inherited by the processes
    with ProcessPoolExecutor(workers, mp_context=get_context('spawn')) as ex:
        for f in as_completed([ex.submit(score, j) for j in jobs]):
            yield f.result()
