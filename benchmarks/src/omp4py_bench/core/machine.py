"""What the benchmarks know about the machine and the Python that runs them."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import platform
import sys

import psutil

__all__ = ["cores", "describe", "omp4py_runtime", "thread_counts", "version_of"]


def cores(override: int | None = None) -> tuple[int, int]:
    """Give the number of cores that the benchmarks can use.

    A batch system (Slurm, a cgroup, `taskset`) limits the processors of the process, so the count is the one that
    the process may use and not the one of the machine. The physical cores come from `psutil`, and `override`
    (`--cores`) is the way to say the real count if it is not detected right.

    Args:
        override: Number of cores to use instead of the detected ones.

    Returns:
        The physical cores and the logical cores.
    """
    count = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    logical = count
    physical = count
    found = psutil.cpu_count(logical=False)
    if found and found <= count:
        physical = found
    if override:
        physical = override
        logical = max(logical, override)
    return physical, logical


def thread_counts(maximum: int) -> list[int]:
    """Give the numbers of threads of a scalability measure: 1, the powers of two and the maximum.

    Args:
        maximum: Most threads to use.

    Returns:
        Increasing list of thread counts that ends in `maximum`, for example `[1, 2, 4, 6]` for 6 or `[1, 2, 4, 8, 12]`
        for 12.
    """
    counts = []
    n = 1
    while n < maximum:
        counts.append(n)
        n *= 2
    counts.append(maximum)
    return counts


def version_of(package: str) -> str | None:
    """Give the installed version of a package, or `None` if it is not installed.

    Args:
        package: Name of the distribution.
    """
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def omp4py_runtime() -> str | None:
    """Tell which runtime of OMP4Py is loaded: `native` (Cython), `pure` (Python, it is chosen with `OMP4PY_PURE=1` or
    it is what there is if the native one was not built) or `None` if OMP4Py is not installed.

    The answer is the one for this process: importing OMP4Py fixes it.
    """
    if importlib.util.find_spec("omp4py") is None:
        return None
    import omp4py  # noqa: PLC0415

    return "native" if "cython" in type(omp4py.omp_get_schedule).__name__ else "pure"


def describe(core_override: int | None = None) -> dict[str, object]:
    """Describe the machine and the Python, to print it and to save it with the results.

    Args:
        core_override: Number of physical cores given by the user.

    Returns:
        A dictionary that can be written as JSON.
    """
    physical, logical = cores(core_override)
    gil = getattr(sys, "_is_gil_enabled", lambda: True)()
    return {
        "python": platform.python_version(),
        "gil": gil,
        "implementation": platform.python_implementation(),
        "system": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "physical_cores": physical,
        "logical_cores": logical,
        "omp4py_runtime": omp4py_runtime(),
        "packages": {
            name: version_of(name) for name in ("omp4py", "pyomp", "numba", "numpy", "cython", "networkx", "psutil")
        },
    }
