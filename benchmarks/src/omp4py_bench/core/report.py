"""The text that the benchmarks print: the machine, the parameters, the table of each benchmark and the final
summary, gains and scalability."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from omp4py_bench.core.backends import BACKENDS
from omp4py_bench.core.benchmark import Benchmark
from omp4py_bench.core.results import MODES, BackendRun, BenchmarkRun

__all__ = [
    "SECTIONS",
    "benchmark_header",
    "environments_table",
    "benchmark_table",
    "gains_table",
    "machine_header",
    "report",
    "run_header",
    "scalability_table",
    "summary_table",
]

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
            f"  omp4py   : {machine['omp4py_runtime'] or 'not installed'} runtime",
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


def run_header(run: BenchmarkRun) -> str:
    """Announce a run that was read from a file: the benchmark, the class and the parameters.

    Args:
        run: The results of the benchmark.
    """
    ranks = f"   {run.ranks} MPI processes (the threads are the ones of each process)" if run.ranks > 1 else ""
    params = ", ".join(f"{key}={_number(value)}" for key, value in run.params.items())
    return "\n".join(["", "-" * WIDTH, f"{run.title}  [{run.name}]   class {run.size}{ranks}", f"  {params}"])


def order_key(backend: BackendRun) -> tuple[bool, int, int]:
    """Give the position of an implementation in the tables: the sequential one, then by mode (`pure`, `hybrid`,
    `compiled`) and in each mode OMP4Py without and with types, and PyOMP at the end.

    Args:
        backend: What happened with the implementation.
    """
    return backend.backend == "pyomp", MODES.index(backend.mode), list(BACKENDS).index(backend.backend)


SECTIONS = ("environments", "tables", "summary", "gains", "scalability")
"""The parts of a report, in the order that they are printed."""

_WORDS = {"min": "best", "max": "worst", "mean": "average", "median": "median"}


def _calculated_from(backend: BackendRun) -> int | None:
    """Give the number of threads that the time with one thread of an implementation was calculated from, if it was."""
    one = backend.one_thread()
    return one[1] if one is not None else None


def _warning(who: str, source: int) -> str:
    return f"warning: {who}there is no measure with 1 thread: it is calculated as {source} x the time with {source} threads"


def benchmark_table(run: BenchmarkRun, stat: str = "min") -> str:
    """Print the times of a benchmark: a row per implementation and mode, a column per number of threads.

    Every cell has the time and the speedup over one thread. If an implementation was not measured with one thread,
    its time with one thread is calculated from the smallest number of threads that was measured, and a warning says
    it. The implementations that did not run say why.

    Args:
        run: The results of the benchmark.
        stat: How the repetitions of a measure are reduced to a time: `min` (the best, the default), `max`, `mean`
            or `median`.
    """
    cells = 18
    head = f"{'implementation':<16}{'mode':<10}" + "".join(f"{n:>{cells}}" for n in run.threads)
    lines = ["", f"  time ({_WORDS[stat]} of the repetitions) and speedup over one thread", "  " + head]
    for backend in run.backends:
        name = f"  {backend.label:<16}{backend.mode:<10}"
        if backend.status != "ok":
            lines.append(f"{name}{backend.status}: {backend.reason}")
            continue
        row = name
        for n in run.threads:
            m = backend.measure(n)
            speed = backend.speedup(n, stat)
            text = "-" if m is None else "WRONG" if m.error else _seconds(m.time(stat))
            if m is not None and not m.error and speed is not None and n > 1:
                text += f"  {speed:5.2f}x"
            row += f"{text:>{cells}}"
        lines.append(row)
        pad = " " * 26
        if (source := _calculated_from(backend)) is not None:
            lines.append(f"  {pad}{_warning('', source)}")
        if backend.note:
            lines.append(f"  {pad}note: {backend.note}")
        wrong = [m for m in backend.measures if m.error]
        if wrong:
            lines.append(f"  {pad}error: {wrong[0].error}")
    return "\n".join(lines)


def measured(runs: Sequence[BenchmarkRun]) -> list[str]:
    """Name the implementations and modes that ran in some of the runs (`OMP4Py [hybrid]`), in the order of the tables.

    Args:
        runs: The runs of one file, as they were read (before they are joined with the ones of other files).
    """
    return [f"{b.label} [{b.mode}]" for b in _columns(runs)]


def environments_table(files: Sequence[tuple[str, dict[str, Any], Sequence[str]]]) -> str:
    """Print where every result file was measured: its Python, whether the GIL was on, the OMP4Py runtime, which
    implementations are in it and the versions of the libraries, so that it is clear what each column of the tables ran on.

    Args:
        files: For every file its name, the description of the machine (see `machine.describe`) and what is in it
            (see `measured`).
    """
    lines = _title("ENVIRONMENTS  (what every file was measured with)")
    rows = []
    for name, info, found in files:
        packages = ", ".join(f"{k} {v}" for k, v in info["packages"].items() if v and k in LIBRARIES)
        rows.append((name, info["python"], "on" if info["gil"] else "off", info["omp4py_runtime"] or "-", ", ".join(found), packages))
    head = ("file", "Python", "GIL", "runtime", "measured", "libraries")
    widths = [max(len(str(r[i])) for r in [head, *rows]) + 2 for i in range(len(head))]
    for row in [head, *rows]:
        lines.append("".join(f"{cell:<{w}}" for cell, w in zip(row, widths, strict=True)).rstrip())
    return "\n".join(lines)


LIBRARIES = ("omp4py", "pyomp", "numba", "cython", "numpy")
"""The libraries whose version `ENVIRONMENTS` shows."""


def _columns(runs: Sequence[BenchmarkRun]) -> list[BackendRun]:
    """Give one run of every implementation and mode that ran in some benchmark, in the order of the tables."""
    found: dict[str, BackendRun] = {}
    for run in runs:
        for backend in run.backends:
            if backend.status == "ok":
                found.setdefault(backend.column, backend)
    return sorted(found.values(), key=order_key)


def _top(runs: Sequence[BenchmarkRun], threads: int | None) -> int:
    return threads or max(max(run.threads) for run in runs)


def _time_at(run: BenchmarkRun, column: str, threads: int, stat: str) -> float | None:
    """Give the time of an implementation with `threads` (the sequential one has only one thread), if it is right."""
    backend = run.backend(*column.split(":"))
    if backend is None:
        return None
    return backend.time(1 if backend.backend == "seq" else threads, stat)


def _title(text: str) -> list[str]:
    return ["", "=" * WIDTH, text, "=" * WIDTH]


def _ratios(values: list[float]) -> str:
    return f"{_gmean(values):.2f}x" if values else "-"


def summary_table(runs: Sequence[BenchmarkRun], threads: int | None = None, stat: str = "min") -> str:
    """Print the final table: for every benchmark the time of each implementation and mode with the most threads.

    The last rows have the geometric mean, over the benchmarks, of how much faster each one is than the sequential
    code and than PyOMP (time of the other / time of this one, so a number over 1 is faster).

    Args:
        runs: The runs of every benchmark.
        threads: Number of threads of the table. By default the largest one that was measured.
        stat: How the repetitions of a measure are reduced to a time: `min` (the best, the default), `max`, `mean`
            or `median`.
    """
    columns = _columns(runs)
    if not runs or not columns:
        return "\n(no results to summarize)"
    top, cells = _top(runs, threads), 13
    lines = _title(f"SUMMARY  (time with {top} threads, {_WORDS[stat]} of the repetitions)")
    lines.append(f"{'':<27}" + "".join(f"{c.label:>{cells}}" for c in columns))
    lines.append(f"{'benchmark':<20}{'class':<7}" + "".join(f"{c.mode:>{cells}}" for c in columns))
    versus: dict[str, dict[str, list[float]]] = {"seq": {c.column: [] for c in columns}, "pyomp": {c.column: [] for c in columns}}
    for run in runs:
        row = f"{run.name + (f' x{run.ranks}' if run.ranks > 1 else ''):<20}{run.size:<7}"
        for c in columns:
            backend = run.backend(c.backend, c.mode)
            if backend is not None and backend.status == "ok" and any(m.error for m in backend.measures):
                row += f"{'WRONG':>{cells}}"
                continue
            seconds = _time_at(run, c.column, top, stat)
            if seconds is None:
                absent = "n/s" if backend is not None and backend.status == "unsupported" else "-"
                row += f"{absent:>{cells}}"
                continue
            row += f"{_seconds(seconds):>{cells}}"
            for other, key in (("seq", "seq:python"), ("pyomp", "pyomp:jit")):
                reference = _time_at(run, key, top, stat)
                if reference and c.backend != other:
                    versus[other][c.column].append(reference / seconds)
        lines.append(row)
    lines.append("-" * WIDTH)
    for key, text in (("seq", "vs sequential"), ("pyomp", "vs PyOMP")):
        if any(versus[key].values()):
            lines.append(f"{text:<27}" + "".join(f"{_ratios(versus[key][c.column]):>{cells}}" for c in columns))
    lines.append("  n/s: the benchmark cannot be written for that implementation;  -: it did not run")
    lines.append("  vs: geometric mean over the benchmarks of (time of the other / time of this one): over 1 is faster")
    return "\n".join(lines)


def _gains(columns: list[BackendRun]) -> list[tuple[str, str, str]]:
    """Give the changes of mode or of implementation whose gain is worth showing: (name, slower column, faster column)."""
    keys = {c.column for c in columns}
    wanted = [
        ("native runtime", "omp4py:pure", "omp4py:hybrid"),
        ("compile", "omp4py:hybrid", "omp4py:compiled"),
        ("types", "omp4py:compiled", "omp4py_typed:compiled"),
        ("everything", "omp4py:pure", "omp4py_typed:compiled"),
    ]
    return [g for g in wanted if g[1] in keys and g[2] in keys]


def gains_table(runs: Sequence[BenchmarkRun], threads: int | None = None, stat: str = "min") -> str:
    """Print what each step of OMP4Py gains: the native runtime, compiling, the types, and the three together.

    For every benchmark it is the time of the slower way divided by the time of the faster one with the same number of
    threads, so 3.00x is three times faster. The last row has the geometric mean. Only the steps whose two sides were
    measured are shown, so a report of one mode has none.

    Args:
        runs: The runs of every benchmark.
        threads: Number of threads of the table. By default the largest one that was measured.
        stat: How the repetitions of a measure are reduced to a time.
    """
    gains = _gains(_columns(runs))
    if not runs or not gains:
        return ""
    top, cells = _top(runs, threads), 19
    lines = _title(f"GAINS  (what each change gives with {top} threads: time before / time after)")
    lines.append(f"{'benchmark':<20}{'class':<7}" + "".join(f"{name:>{cells}}" for name, _, _ in gains))
    found: list[list[float]] = [[] for _ in gains]
    for run in runs:
        row = f"{run.name + (f' x{run.ranks}' if run.ranks > 1 else ''):<20}{run.size:<7}"
        for i, (_, before, after) in enumerate(gains):
            a, b = _time_at(run, before, top, stat), _time_at(run, after, top, stat)
            if a and b:
                found[i].append(a / b)
            row += f"{f'{a / b:.2f}x' if a and b else '-':>{cells}}"
        lines.append(row)
    lines.append("-" * WIDTH)
    lines.append(f"{'geomean':<27}" + "".join(f"{_ratios(values):>{cells}}" for values in found))
    for name, before, after in gains:
        lines.append(f"  {name}: {before.replace(':', ' ')} -> {after.replace(':', ' ')}")
    return "\n".join(lines)


def scalability_table(runs: Sequence[BenchmarkRun], stat: str = "min") -> str:
    """Print how every implementation and mode scales: with each number of threads, the geometric mean over the
    benchmarks of the speedup over one thread and of the efficiency (the speedup divided by the threads).

    It also says how stable the measures are: how much the repetitions of the same measure differ.

    Args:
        runs: The runs of every benchmark.
        stat: How the repetitions of a measure are reduced to a time.
    """
    columns = [c for c in _columns(runs) if c.backend != "seq"]
    counts = sorted({n for run in runs for n in run.threads if n > 1})
    if not columns or not counts:
        return ""
    cells = 17
    lines = _title("SCALABILITY  (geometric mean over the benchmarks of the speedup over one thread, and efficiency)")
    lines.append(f"{'implementation':<16}{'mode':<10}" + "".join(f"{n:>{cells}}" for n in counts))
    calculated: dict[str, int] = {}
    for c in columns:
        row = f"{c.label:<16}{c.mode:<10}"
        for n in counts:
            speedups = []
            for run in runs:
                backend = run.backend(c.backend, c.mode)
                if backend is None or backend.time(n, stat) is None:
                    continue
                if (speed := backend.speedup(n, stat)) is not None:
                    speedups.append(speed)
                    if (source := _calculated_from(backend)) is not None:
                        calculated[f"{c.label} {c.mode}"] = source
            row += f"{(f'{_gmean(speedups):.2f}x {_gmean(speedups) / n * 100:3.0f}%' if speedups else '-'):>{cells}}"
        lines.append(row)
    lines.extend(f"  {_warning(f'{who}: ', source)}" for who, source in calculated.items())
    spreads = sorted(
        (m.spread, run.name, f"{b.label} {b.mode}", m.threads)
        for run in runs
        for b in run.backends
        if b.status == "ok"
        for m in b.measures
        if len(m.times) > 1
    )
    if spreads:
        median, (worst, name, who, n) = spreads[len(spreads) // 2][0], spreads[-1]
        lines.append(
            f"  stability: the longest repetition is {median * 100:.0f}% over the shortest (median of the measures); the"
            f" worst is {worst * 100:.0f}% ({name}, {who}, {n} threads)",
        )
        if worst > NOISY:
            lines.append("  warning: some measures are noisy: use more --repeats, or `--stat median` or `min`")
    return "\n".join(lines)


def report(runs: Sequence[BenchmarkRun], sections: Sequence[str] = SECTIONS, threads: int | None = None, stat: str = "min") -> str:
    """Print the parts of a report that come after the table of every benchmark.

    Args:
        runs: The runs of every benchmark.
        sections: Which of `summary`, `gains` and `scalability` to print (`tables` is printed by the caller).
        threads: Number of threads of the summary and the gains. By default the largest one that was measured.
        stat: How the repetitions of a measure are reduced to a time.
    """
    parts = {
        "summary": lambda: summary_table(runs, threads, stat),
        "gains": lambda: gains_table(runs, threads, stat),
        "scalability": lambda: scalability_table(runs, stat),
    }
    return "\n".join(text for name, make in parts.items() if name in sections and (text := make()))


NOISY = 0.25
"""Spread of the repetitions (longest over shortest, minus one) over which the report warns of noise."""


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
