"""The threads of a run, and parallel runs in one process each."""
from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from multiprocessing import get_context

THREADS = int(os.environ['OMP_NUM_THREADS'])                                   # set in umcd/__init__.py


@contextmanager
def limited(threads: int = THREADS):
    """Numba, PyTorch, OpenCV, numpy and the other libraries that are loaded use at most this many threads."""
    import cv2
    from threadpoolctl import threadpool_limits
    libraries = [(cv2.getNumThreads, cv2.setNumThreads)] + [(m.get_num_threads, m.set_num_threads) for m in map(sys.modules.get, ('numba', 'torch')) if m]
    before = [get() for get, _ in libraries]
    for (_, use), n in zip(libraries, before):
        use(min(threads, n))
    try:
        with threadpool_limits(threads):
            yield
    finally:
        for (_, use), n in zip(libraries, before):
            use(n)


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
