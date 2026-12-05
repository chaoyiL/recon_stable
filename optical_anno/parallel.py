"""Run independent per-frame jobs with one copy of the shared data per worker."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context

import cv2


def _start(function, shared):
    global _frame_job
    cv2.setNumThreads(1)
    _frame_job = partial(function, *shared)


def _run(job):
    return _frame_job(job)


def frame_results(function, shared, jobs, workers):
    """Yield per-frame results in input order."""
    if workers == 1:
        yield from map(partial(function, *shared), jobs)
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn'),
                             initializer=_start, initargs=(function, shared)) as pool:
        yield from pool.map(_run, jobs)
