"""The benchmarks.

Every sub-package has the implementations of one program and defines `BENCHMARK` or, when the same program is measured
in several ways (a loop with a static and with a dynamic schedule), `BENCHMARKS`. See `omp4py_bench.core.benchmark` for
what a benchmark contains.
"""

from __future__ import annotations

import importlib
import pkgutil

from omp4py_bench.core.benchmark import Benchmark

__all__ = ["get", "names", "skipped"]

ORDER = (
    "pi", "pi-dynamic", "quad", "mandelbrot", "mandelbrot-dynamic", "collatz", "collatz-dynamic", "fib", "qsort",
    "maze", "fft", "jacobi", "jacobi-mpi", "lud", "md", "graphc", "wordcount",
)
"""Order in which the benchmarks are listed and run: loops, then tasks, then the larger programs."""

_registry: dict[str, Benchmark] = {}
_skipped: dict[str, str] = {}


def _load() -> dict[str, Benchmark]:
    if not _registry and not _skipped:
        for module in pkgutil.iter_modules(__path__):
            if not module.ispkg:
                continue
            try:
                package = importlib.import_module(f"omp4py_bench.suite.{module.name}")
            except ImportError as error:  # a package that it needs is not installed: the others still work
                _skipped[module.name] = f"it needs a package that is not installed ({error})"
                continue
            found = getattr(package, "BENCHMARKS", None) or [package.BENCHMARK]
            for bench in found:
                _registry[bench.name] = bench
    return _registry


def skipped() -> dict[str, str]:
    """Give the benchmarks that cannot be loaded here, with the reason."""
    _load()
    return dict(_skipped)


def names() -> list[str]:
    """Give the names of the benchmarks, in the order in which they run."""
    return sorted(_load(), key=lambda n: (ORDER.index(n) if n in ORDER else len(ORDER), n))


def get(name: str) -> Benchmark:
    """Give a benchmark by name.

    Args:
        name: Name of the benchmark.

    Raises:
        KeyError: If there is no benchmark with that name.
    """
    if name not in _load():
        msg = f"there is no benchmark {name!r} (benchmarks: {', '.join(names())})"
        raise KeyError(msg)
    return _load()[name]
