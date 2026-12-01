"""The text that the benchmarks print: the machine, the parameters, the table of each benchmark and the final
summary."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from omp4py_bench.core.backends import BACKENDS
from omp4py_bench.core.benchmark import Benchmark
from omp4py_bench.core.results import BackendRun, BenchmarkRun

__all__ = ["benchmark_header", "benchmark_table", "machine_header", "summary_table"]

WIDTH = 100


def machine_header(machine: dict[str, Any], threads: Sequence[int]) -> str:
    """Describe the machine and the Python at the top of a run.

    Args:
        machine: Description from `machine.describe`.
        threads: Numbers of threads that will be measured.
    """
    packages = ", ".join(f"{k} {v}" for k, v in machine["packages"].items() if v)
    gil = "enabled" if machine["gil"] else "disabled (free-threaded)"
    return "\n".join(
        [
            "=" * WIDTH,
            "omp4py-bench",
            f"  system   : {machine['system']} ({machine['machine']}), "
            f"{machine['physical_cores']} cores, {machine['logical_cores']} logical",
            f"  python   : {machine['implementation']} {machine['python']}, GIL {gil}",
            f"  packages : {packages}",
            f"  threads  : {', '.join(map(str, threads))}",
            "=" * WIDTH,
        ],
    )


def benchmark_header(bench: Benchmark, size: str, params: dict[str, Any], ranks: int = 1) -> str:
    """Announce a benchmark: what it computes and the parameters that it is going to run with.

    Args:
        bench: The benchmark.
        size: Size class.
        params: Parameters of the run.
        ranks: Number of MPI processes (shown only for an MPI benchmark).
    """
    lines = ["", "-" * WIDTH, f"{bench.title}  [{bench.name}]   class {size}", f"  {bench.description}"]
    if bench.directives:
        lines.append(f"  uses     : {', '.join(bench.directives)}")
    if bench.in_process:
        lines.append(f"  ranks    : {ranks}   MPI processes (the threads are the ones of each process)")
    for key, value in params.items():
        lines.append(f"  {key:<9}: {_number(value)}   {bench.meanings.get(key, '')}")
    return "\n".join(lines)


def benchmark_table(run: BenchmarkRun) -> str:
    """Print the times of a benchmark: a row per implementation, a column per number of threads.

    Every cell has the best time and the speedup over one thread. The implementations that did not run say why.

    Args:
        run: The results of the benchmark.
    """
    cells = 18
    head = f"{'':<16}" + "".join(f"{n:>{cells}}" for n in run.threads)
    lines = ["", "  time (best of the repetitions) and speedup over one thread", "  " + head]
    for backend in run.backends:
        if backend.status != "ok":
            lines.append(f"  {backend.label:<16}{backend.status}: {backend.reason}")
            continue
        row = f"  {backend.label:<16}"
        for n in run.threads:
            m = backend.measure(n)
            if m is None:
                row += f"{'-':>{cells}}"
                continue
            speed = backend.speedup(n)
            text = f"{_seconds(m.best)}" + (f"  {speed:5.2f}x" if speed is not None and n > 1 else "")
            if m.error:
                text = "WRONG"
            row += f"{text:>{cells}}"
        lines.append(row)
        for note in filter(None, [backend.note]):
            lines.append(f"  {'':<16}note: {note}")
        wrong = [m for m in backend.measures if m.error]
        if wrong:
            lines.append(f"  {'':<16}error: {wrong[0].error}")
    return "\n".join(lines)


def summary_table(runs: Sequence[BenchmarkRun], threads: int | None = None) -> str:
    """Print the final table: for every benchmark the time and the speedup of each implementation with the most threads.

    The last rows have the geometric mean of the speedups and, if PyOMP ran, how much faster or slower than PyOMP every
    implementation is (times PyOMP / times the implementation, so a number over 1 is faster than PyOMP).

    Args:
        runs: The runs of every benchmark.
        threads: Number of threads of the table. By default the largest one that was measured.
    """
    keys: list[str] = []
    labels: dict[str, str] = {}
    for run in runs:
        for backend in run.backends:
            if backend.status == "ok" and backend.backend not in keys:
                keys.append(backend.backend)
                labels[backend.backend] = backend.label
    if not runs or not keys:
        return "\n(no results to summarize)"
    top = threads or max(max(run.threads) for run in runs)
    cells = 20
    lines = [
        "",
        "=" * WIDTH,
        f"SUMMARY  ({top} threads: time, speedup over one thread, efficiency)",
        "=" * WIDTH,
        f"{'benchmark':<20}{'class':<7}" + "".join(f"{labels[k]:>{cells}}" for k in keys),
    ]
    speedups: dict[str, list[float]] = {k: [] for k in keys}
    ratios: dict[str, list[float]] = {k: [] for k in keys}
    for run in runs:
        row = f"{run.name + (f' x{run.ranks}' if run.ranks > 1 else ''):<20}{run.size:<7}"
        reference = _time(run.backend("pyomp"), top)
        for key in keys:
            backend = run.backend(key)
            m = (backend.measure(1 if not BACKENDS[key].parallel else top)) if backend else None
            if backend is None or backend.status != "ok" or m is None:
                reason = "n/s" if backend and backend.status == "unsupported" else "-"
                row += f"{reason:>{cells}}"
                continue
            speed = backend.speedup(top)
            if m.error:
                row += f"{'WRONG':>{cells}}"
                continue
            text = f"{_seconds(m.best)}"
            if speed is not None:
                text += f"  {speed:4.1f}x {speed / top * 100:3.0f}%"
                speedups[key].append(speed)
            row += f"{text:>{cells}}"
            if reference and key not in {"pyomp", "seq"}:
                ratios[key].append(reference / m.best)
        lines.append(row)
    lines.append("-" * WIDTH)
    lines.append(
        f"{'geomean':<27}"
        + "".join(f"{_gmean(speedups[k]):>{cells - 6}.2f}x{'':<5}" if speedups[k] else f"{'-':>{cells}}" for k in keys),
    )
    if any(ratios.values()):
        lines.append(
            f"{'vs PyOMP':<27}" + "".join(f"{_gmean(ratios[k]):>{cells - 6}.2f}x{'':<5}" if ratios[k] else f"{'-':>{cells}}" for k in keys),
        )
        lines.append("  (geometric mean of the speedups; 'vs PyOMP' is PyOMP time / time, over 1 means faster than PyOMP)")
    lines.append("  n/s: the benchmark cannot be written for that implementation;  -: it did not run")
    return "\n".join(lines)


def _time(backend: BackendRun | None, threads: int) -> float | None:
    if backend is None or backend.status != "ok":
        return None
    m = backend.measure(threads)
    return m.best if m is not None and not m.error else None


def _seconds(value: float) -> str:
    if value >= 100:
        return f"{value:.0f}s"
    if value >= 1:
        return f"{value:.2f}s"
    return f"{value * 1000:.0f}ms"


def _gmean(values: list[float]) -> float:
    return math.exp(sum(math.log(v) for v in values) / len(values)) if values else float("nan")


def _number(value: Any) -> str:
    if isinstance(value, int) and not isinstance(value, bool):
        return f"{value:,}"
    return str(value)
