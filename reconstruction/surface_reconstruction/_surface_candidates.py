"""Solve independent surface hypotheses with a reusable process pool.

The parent evaluates candidate costs, so workers return only the optimizer fields
needed by selection. Separate interpreters use single-threaded BLAS without
changing the caller's environment.
"""

from __future__ import annotations

import atexit
import multiprocessing
from multiprocessing.connection import Connection, wait
from numbers import Integral
import os
from pathlib import Path
import pickle
import subprocess
import sys
import threading
from types import SimpleNamespace

from scipy.optimize import least_squares

try:
    from threadpoolctl import ThreadpoolController
except ImportError:
    ThreadpoolController = None

if __package__:
    from ._surface_fit import try_fit_interior
else:
    from _surface_fit import try_fit_interior


_THREAD_ENVIRONMENT = (
    "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
)
_WORKER_ENVIRONMENT = "RECON_SURFACE_CANDIDATE_WORKER"
_OWNER_PID = os.getpid()
_pools = {}
_pools_lock = threading.Lock()
_blas_controller = None
_blas_controller_lock = threading.Lock()


def solve_candidate(evaluate, seed, solver_options, *, temporal=False):
    """Solve one seed with the same options for serial and worker execution.

    ``seed`` is a coefficient array and ``evaluate(x, jac=False)`` accepts its
    flattened form. ``temporal`` enables the interior solver used with a prior.
    Numerical and solver exceptions propagate to the caller.
    """
    result = (
        try_fit_interior(evaluate, seed.ravel(), **solver_options)
        if temporal else None
    )
    if result is None:
        result = least_squares(
            evaluate, seed.ravel(), jac=lambda x: evaluate(x, True),
            method="trf", loss="soft_l1", **solver_options,
        )
    return result


def _serial_candidates(evaluate, seeds, solver_options):
    return [solve_candidate(evaluate, seed, solver_options) for seed in seeds]


class _PoolFailure(Exception):
    """A worker or its transport failed, rather than a candidate solve."""


class _CandidatePool:
    def __init__(self, workers):
        environment = os.environ.copy()
        environment.update({name: "1" for name in _THREAD_ENVIRONMENT})
        environment[_WORKER_ENVIRONMENT] = "1"
        self.processes = []
        self.connections = []
        self.lock = threading.RLock()
        self.closed = False
        try:
            for _ in range(workers):
                parent, child = multiprocessing.Pipe()
                try:
                    process = subprocess.Popen(
                        [sys.executable, os.path.abspath(__file__), "--worker", str(child.fileno())],
                        pass_fds=(child.fileno(),), env=environment,
                    )
                except BaseException:
                    parent.close()
                    raise
                finally:
                    child.close()
                self.processes.append(process)
                self.connections.append(parent)
        except BaseException:
            self.close()
            raise

    def close(self):
        # A concurrent caller may still be reading from these connections.
        with self.lock:
            if self.closed:
                return
            self.closed = True
            for process in self.processes:
                if process.poll() is None:
                    try:
                        process.kill()
                    except OSError:
                        pass
            for connection in self.connections:
                connection.close()
            for process in self.processes:
                process.wait()

    def solve(self, payloads):
        # Serializing batches avoids interleaving responses when callers share a pool.
        with self.lock:
            if self.closed:
                raise _PoolFailure("Surface candidate pool is closed")
            results = [None] * len(payloads)
            pending = iter(enumerate(payloads))
            active = {}
            try:
                for connection in self.connections:
                    index, payload = next(pending, (None, None))
                    if index is None:
                        break
                    connection.send_bytes(payload)
                    active[connection] = index
                while active:
                    for connection in wait(active):
                        index = active.pop(connection)
                        message = connection.recv()
                        if not isinstance(message, tuple) or len(message) != 2:
                            raise _PoolFailure("Invalid surface candidate response")
                        status, value = message
                        if status == "transport_error":
                            raise _PoolFailure(value)
                        if status not in ("result", "error"):
                            raise _PoolFailure("Unknown surface candidate response")
                        if status == "error" and not isinstance(value, Exception):
                            raise _PoolFailure("Invalid surface candidate exception")
                        results[index] = (status, value)
                        next_index, payload = next(pending, (None, None))
                        if next_index is not None:
                            connection.send_bytes(payload)
                            active[connection] = next_index
            except BaseException as error:
                # Close while holding the batch lock. A waiting caller must never
                # consume leftover replies from this interrupted batch.
                self.close()
                if not isinstance(error, Exception):
                    raise
                raise _PoolFailure("Surface candidate worker communication failed") from error
            for status, value in results:
                if status == "error":
                    raise value
            return [value for _, value in results]


def _available_cpus():
    if hasattr(os, "sched_getaffinity"):
        try:
            return len(os.sched_getaffinity(0))
        except OSError:
            pass
    return os.cpu_count() or 1


def _can_start_pool(workers):
    return (
        os.getpid() == _OWNER_PID
        and os.environ.get(_WORKER_ENVIRONMENT) != "1"
        and multiprocessing.current_process().name == "MainProcess"
        and os.name == "posix"
        and _available_cpus() >= workers
    )


def _blas_is_single_threaded():
    global _blas_controller
    if ThreadpoolController is None:
        return False
    try:
        with _blas_controller_lock:
            if _blas_controller is None:
                # SciPy and NumPy have already been imported at this point.
                _blas_controller = ThreadpoolController()
            info = _blas_controller.info()
        blas = [library for library in info if library["user_api"] == "blas"]
        return bool(blas) and all(library["num_threads"] == 1 for library in blas)
    except Exception:
        return False


def _get_pool(workers):
    with _pools_lock:
        pool = _pools.get(workers)
        if pool is None or pool.closed:
            pool = _CandidatePool(workers)
            _pools[workers] = pool
        return pool


def _discard_pool(workers, pool):
    with _pools_lock:
        if _pools.get(workers) is pool:
            del _pools[workers]
        else:
            return
    pool.close()


def _shutdown_pools():
    if os.getpid() != _OWNER_PID:
        return
    with _pools_lock:
        pools = list(_pools.values())
        _pools.clear()
    for pool in pools:
        pool.close()


atexit.register(_shutdown_pools)


def _close_inherited_connections():
    # A forked child must neither retain nor operate the parent's connections.
    for pool in _pools.values():
        for connection in pool.connections:
            connection.close()
    _pools.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_close_inherited_connections)


def solve_cold_candidates(evaluate, seeds, solver_options, *, workers=4):
    """Return every cold-start result in seed order.

    ``workers=1`` forces serial execution. The pool is created lazily and
    reused by calls with the same worker count. Parallel work requires the
    caller's detected BLAS libraries to use one thread, matching the workers.
    Unavailable workers or an unpicklable evaluator use the same serial solver.
    Worker-side numerical errors propagate and are never treated as pool failures.
    """
    if isinstance(workers, bool) or not isinstance(workers, Integral) or workers < 1:
        raise ValueError("workers must be a positive integer")
    seeds = list(seeds)
    count = min(int(workers), len(seeds), _available_cpus())
    if count <= 1 or not _can_start_pool(count) or not _blas_is_single_threaded():
        return _serial_candidates(evaluate, seeds, solver_options)
    try:
        payloads = [pickle.dumps((evaluate, seed, solver_options), protocol=pickle.HIGHEST_PROTOCOL)
                    for seed in seeds]
    except Exception:
        return _serial_candidates(evaluate, seeds, solver_options)
    try:
        pool = _get_pool(count)
    except (OSError, ValueError):
        return _serial_candidates(evaluate, seeds, solver_options)
    try:
        return pool.solve(payloads)
    except _PoolFailure:
        _discard_pool(count, pool)
        return _serial_candidates(evaluate, seeds, solver_options)



def _worker_main(fd):
    # Both package imports and direct execution of run_reconstruction.py work.
    project_root = str(Path(__file__).resolve().parents[2])
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    connection = Connection(fd)
    try:
        while True:
            try:
                payload = connection.recv_bytes()
            except EOFError:
                return
            try:
                evaluate, seed, solver_options = pickle.loads(payload)
            except Exception as error:
                connection.send(("transport_error", repr(error)))
                continue
            try:
                result = solve_candidate(evaluate, seed, solver_options)
                response = ("result", SimpleNamespace(
                    x=result.x, success=result.success, nfev=result.nfev,
                ))
            except Exception as error:
                response = ("error", error)
            try:
                connection.send(response)
            except Exception as error:
                connection.send(("transport_error", repr(error)))
    except (EOFError, OSError):
        return
    finally:
        connection.close()


if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] == "--worker":
    _worker_main(int(sys.argv[2]))
