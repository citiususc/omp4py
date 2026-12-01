"""Choosing the size class of a benchmark from the machine, so a run lasts a few seconds without asking for a size."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from omp4py_bench.core.backends import Backend
from omp4py_bench.core.benchmark import CLASSES, Benchmark
from omp4py_bench.core.runner import PREFERENCE, run_backend

__all__ = ["choose_size"]


def choose_size(  # noqa: PLR0913
    bench: Benchmark,
    backends: Sequence[Backend],
    threads: int,
    target: float,
    compile_mode: str = "no",
    log: Callable[[str], None] = print,
) -> str:
    """Choose the biggest class that is expected to take about `target` seconds with every thread.

    The smallest class is run with one thread with the fastest implementation that works (the compiled one with types,
    if there is), and the times of the other classes with every thread are guessed from it with the `work` of the
    benchmark, assuming that the threads divide the time.

    Args:
        bench: The benchmark.
        backends: The backends that are going to run.
        threads: Number of threads of the largest measure.
        target: Seconds that the largest measure should take.
        compile_mode: `yes` or `no`: whether the OMP4Py kernels are compiled.
        log: Where the progress is written.

    Returns:
        The class, `S` if nothing could be measured.
    """
    available = {b.key: b for b in backends if not b.reason and b.key not in bench.unsupported}
    smallest = bench.parameters("S")
    for key in PREFERENCE:
        if key not in available:
            continue
        run, _ = run_backend(bench, available[key], smallest, [1], 3, False, compile_mode, log=lambda _text: None)
        if run.status != "ok" or not run.measures:
            log(f"    {key} could not be timed to choose the size: {run.reason}")
            continue
        # The smallest class is timed with ONE thread: with all of them, the time is mostly the cost of starting the
        # threads (milliseconds), which has nothing to do with the work and would make every class look too slow.
        # The time with every thread is the one of one thread divided by their number (the best that can happen), so
        # a compiled implementation, which is fast, gets a big class.
        seconds = run.measures[0].best / threads
        base = bench.work(smallest)
        for size in reversed(CLASSES):
            if size in bench.classes and seconds * bench.work(bench.classes[size]) / base <= target:
                return size
        return "S"
    return "S"
