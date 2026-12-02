"""The results of a run, and how they are saved and read back (JSON)."""

from __future__ import annotations

import json
import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

__all__ = ["MODES", "STATS", "BackendRun", "BenchmarkRun", "Measure", "load", "save", "stat_name"]

STATS = {"min": min, "max": max, "mean": statistics.fmean, "median": statistics.median}
"""How the times of the repetitions of a measure are reduced to one: the shortest, the longest, the mean or the median."""

MODES = ("python", "pure", "hybrid", "compiled", "jit")
"""The ways in which an implementation runs, in the order of the tables: `python` is the sequential reference; for OMP4Py,
`pure` is Python code with the runtime in Python, `hybrid` is Python code with the native (Cython) runtime and `compiled`
is the code compiled with Cython too; `jit` is PyOMP, which Numba compiles when the function is called."""


def stat_name(name: str) -> str:
    """Give the name of a way to reduce the repetitions (`average` is `mean`).

    Args:
        name: `min`, `max`, `mean` (or `average`) or `median`.

    Raises:
        ValueError: If it is none of them.
    """
    name = "mean" if name == "average" else name
    if name not in STATS:
        msg = f"unknown way to treat the repetitions {name!r} (choose from {', '.join(STATS)}, average)"
        raise ValueError(msg)
    return name


@dataclass
class Measure:
    """The times of one implementation with one number of threads.

    Attributes:
        threads: Number of threads.
        times: Seconds of each repetition.
        value: Short text of the result (for example the estimate of pi).
        error: What is wrong with the result, `None` if it is right.
    """

    threads: int
    times: list[float]
    value: str = ""
    error: str | None = None

    def time(self, stat: str = "min") -> float:
        """Reduce the times of the repetitions to one.

        Args:
            stat: `min` (the best time, the default), `max`, `mean` or `median`.
        """
        return STATS[stat](self.times)

    @property
    def spread(self) -> float:
        """How much the repetitions differ: the longest over the shortest, minus one (0.2 is a 20 % difference)."""
        return max(self.times) / min(self.times) - 1 if min(self.times) > 0 else 0.0


@dataclass
class BackendRun:
    """What happened with an implementation in a benchmark.

    Attributes:
        backend: Key of the implementation (`seq`, `omp4py`, `omp4py_typed` or `pyomp`).
        label: Name shown in the tables.
        status: `ok`, `unsupported` (the benchmark cannot be written for it), `unavailable` (not installed) or `failed`.
        reason: Why it is not `ok`.
        note: Something to know about the run.
        verified: `True` if its result for the smallest size is the sequential one, `None` if it was not checked.
        measures: The times, by increasing number of threads.
        mode: How it ran, one of `MODES`.
    """

    backend: str
    label: str
    status: str = "ok"
    reason: str = ""
    note: str = ""
    verified: bool | None = None
    measures: list[Measure] = field(default_factory=list)
    mode: str = "python"

    @property
    def column(self) -> str:
        """Identify the implementation and the mode: the same implementation in two modes is two columns."""
        return f"{self.backend}:{self.mode}"

    def measure(self, threads: int) -> Measure | None:
        """Give the measure with a number of threads, if there is one."""
        return next((m for m in self.measures if m.threads == threads), None)

    def one_thread(self, stat: str = "min") -> tuple[float, int | None] | None:
        """Give the time with one thread, which is what the speedup is over.

        If there is no measure with one thread, the time is calculated from the one with the fewest threads, `n`, as
        `n` times its time: it assumes that the code scales perfectly up to those `n` threads.

        Args:
            stat: How the repetitions are reduced to a time (see `Measure.time`).

        Returns:
            The time and, if it was calculated, the number of threads of the measure that it was calculated from
            (`None` if it was measured). `None` if there are no measures.
        """
        if (one := self.measure(1)) is not None:
            return one.time(stat), None
        if not self.measures:
            return None
        fewest = min(self.measures, key=lambda m: m.threads)
        return fewest.time(stat) * fewest.threads, fewest.threads

    def speedup(self, threads: int, stat: str = "min") -> float | None:
        """Give the time with one thread divided by the time with `threads` (see `one_thread`).

        Args:
            threads: Number of threads.
            stat: How the repetitions are reduced to a time (see `Measure.time`).
        """
        one, many = self.one_thread(stat), self.measure(threads)
        if one is None or many is None or many.time(stat) == 0:
            return None
        return one[0] / many.time(stat)

    def time(self, threads: int, stat: str = "min") -> float | None:
        """Give the time with a number of threads, `None` if it did not run, was not measured or is wrong.

        Args:
            threads: Number of threads.
            stat: How the repetitions are reduced to a time (see `Measure.time`).
        """
        m = self.measure(threads)
        return m.time(stat) if self.status == "ok" and m is not None and not m.error else None


@dataclass
class BenchmarkRun:
    """The run of a benchmark.

    Attributes:
        name: Name of the benchmark.
        title: Title of the benchmark.
        size: Size class that was run.
        params: Parameters of the run.
        threads: Numbers of threads that were measured (of each MPI process, in an MPI benchmark).
        backends: What happened with each implementation.
        ranks: Number of MPI processes, 1 if the benchmark does not use MPI.
    """

    name: str
    title: str
    size: str
    params: dict[str, Any]
    threads: list[int]
    backends: list[BackendRun] = field(default_factory=list)
    ranks: int = 1

    def backend(self, key: str, mode: str | None = None) -> BackendRun | None:
        """Give the run of an implementation, if there is one.

        Args:
            key: Key of the implementation.
            mode: Mode of the run. By default, the first one that there is.
        """
        return next((b for b in self.backends if b.backend == key and mode in (None, b.mode)), None)


def save(path: str | Path, machine: dict[str, Any], runs: list[BenchmarkRun]) -> None:
    """Write the results to a JSON file.

    Args:
        path: File to write.
        machine: Description of the machine and the Python (see `machine.describe`).
        runs: The runs of the benchmarks.
    """
    data = {"machine": machine, "runs": [asdict(run) for run in runs]}
    Path(path).write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def load(path: str | Path) -> tuple[dict[str, Any], list[BenchmarkRun]]:
    """Read the results of a JSON file.

    Args:
        path: File written by `save`.

    Returns:
        The description of the machine and the runs.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    runs = []
    for raw in data["runs"]:
        backends = [
            BackendRun(**{**b, "measures": [Measure(**m) for m in b["measures"]]}) for b in raw["backends"]
        ]
        runs.append(BenchmarkRun(**{**raw, "backends": backends}))
    return data["machine"], runs
