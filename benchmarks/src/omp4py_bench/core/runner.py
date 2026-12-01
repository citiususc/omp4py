"""Running a benchmark: every implementation in a process of its own, with each number of threads, and compared."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from collections.abc import Callable, Sequence
from typing import Any

from omp4py_bench.core.backends import Backend
from omp4py_bench.core.benchmark import Benchmark
from omp4py_bench.core.results import BackendRun, BenchmarkRun, Measure
from omp4py_bench.core.worker import MARK, normalize, work

__all__ = ["PREFERENCE", "run_backend", "run_benchmark"]

Log = Callable[[str], None]

PREFERENCE = ("omp4py_typed", "pyomp", "omp4py", "seq")
"""Order in which a backend is chosen when only one is needed (for example to guess the time of a size)."""


def run_backend(  # noqa: PLR0913
    bench: Benchmark,
    backend: Backend,
    params: dict[str, Any],
    threads: Sequence[int],
    repeats: int,
    verify: bool,  # noqa: FBT001
    compile_mode: str,
    reference: Any = None,
    timeout: float | None = None,
    log: Log = print,
) -> tuple[BackendRun, Any]:
    """Run one implementation of a benchmark in its own process.

    Args:
        bench: The benchmark.
        backend: The implementation.
        params: Parameters to run with.
        threads: Numbers of threads to measure.
        repeats: Times that each measure is repeated.
        verify: Whether to compare the implementation with the sequential one on the smallest size first.
        compile_mode: `yes` or `no`: whether the OMP4Py kernels are compiled.
        reference: The result of another implementation, to compare with.
        timeout: Seconds after which the process is killed, `None` for no limit.
        log: Where the progress is written.

    Returns:
        What happened, and the first result of the implementation if it is right.
    """
    run = BackendRun(backend.key, backend.display(), compiled=backend.compiled)
    if backend.key in bench.unsupported:
        run.status, run.reason = "unsupported", bench.unsupported[backend.key]
        return run, None
    job = {
        "benchmark": bench.name,
        "backend": backend.key,
        "params": params,
        "threads": list(threads),
        "repeats": repeats,
        "verify": verify and backend.key != "seq",
        "compile": compile_mode,
        "reference": reference,
    }
    if bench.in_process:  # an MPI program: the process that `mpirun` started is the one that has to run it
        answer, tail, code = work(job), [], 0
        timeout = None
    else:
        answer, tail, code = _in_a_process(job, timeout, log)
    if answer is None:
        why = f"killed after {timeout:g} s" if timeout and code < 0 else f"the process ended with code {code}"
        last = next((t.strip() for t in reversed(tail) if t.strip() and not t.startswith("    ")), "")
        run.status, run.reason = "failed", f"{why}" + (f": {last[:140]}" if last else "")
        return run, None
    run.status, run.reason, run.note, run.verified = answer["status"], answer["reason"], answer["note"], answer["verified"]
    run.measures = [Measure(**m) for m in answer["measures"]]
    return run, normalize(answer["first"])


def _in_a_process(job: dict[str, Any], timeout: float | None, log: Log) -> tuple[dict[str, Any] | None, list[str], int]:
    """Run a job in a process of its own, so that a crash or a hang does not touch the rest.

    Args:
        job: The job, see `omp4py_bench.core.worker.work`.
        timeout: Seconds after which the process is killed, `None` for no limit.
        log: Where the progress is written.

    Returns:
        The answer of the process (`None` if it did not give one), the lines that it wrote and its exit code.
    """
    process = subprocess.Popen(  # noqa: S603
        [sys.executable, "-m", "omp4py_bench.core.worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    timer = threading.Timer(timeout, process.kill) if timeout else None
    if timer:
        timer.start()
    assert process.stdin is not None  # noqa: S101
    assert process.stdout is not None  # noqa: S101
    process.stdin.write(json.dumps(job))
    process.stdin.close()
    answer: dict[str, Any] | None = None
    tail: list[str] = []
    for line in process.stdout:
        if line.startswith(MARK):
            answer = json.loads(line[len(MARK):])
        elif line.strip():
            tail.append(line.rstrip())
            log(line.rstrip())
    code = process.wait()
    if timer:
        timer.cancel()
    return answer, tail, code


def run_benchmark(  # noqa: PLR0913
    bench: Benchmark,
    size: str,
    params: dict[str, Any],
    threads: Sequence[int],
    backends: Sequence[Backend],
    repeats: int = 3,
    verify: bool = True,  # noqa: FBT001, FBT002
    compile_mode: str = "no",
    timeout: float | None = None,
    log: Log = print,
) -> BenchmarkRun:
    """Run a benchmark with the backends and the numbers of threads.

    The results of the implementations are compared with each other: the first one that is right is the reference.

    Args:
        bench: The benchmark.
        size: Size class (only to say it in the results).
        params: Parameters to run with.
        threads: Numbers of threads to measure.
        backends: The backends to run.
        repeats: Times that each measure is repeated.
        verify: Whether to compare every implementation with the sequential one on the smallest size first.
        compile_mode: `yes` or `no`: whether the OMP4Py kernels are compiled.
        timeout: Seconds after which the process of an implementation is killed.
        log: Where the progress is written.

    Returns:
        The results.
    """
    result = BenchmarkRun(bench.name, bench.title, size, params, list(threads))
    reference: Any = None
    for backend in backends:
        if backend.reason:  # not installed here
            result.backends.append(
                BackendRun(backend.key, backend.display(), "unavailable", backend.reason, compiled=backend.compiled),
            )
            continue
        run, first = run_backend(bench, backend, params, threads, repeats, verify, compile_mode, reference, timeout, log)
        result.backends.append(run)
        if reference is None and first is not None:
            reference = first
    return result
