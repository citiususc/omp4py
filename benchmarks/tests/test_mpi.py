"""MPI and OpenMP together: the `jacobi-mpi` benchmark run by `mpiexec` with two processes.

It needs the optional `mpi` extra (`mpi4py` and an MPI library) and OMP4Py, so it is skipped when one is missing. The
other tests of the suite do not need them.
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.skipif(importlib.util.find_spec("mpi4py") is None, reason="mpi4py is not installed (the `mpi` extra)"),
    pytest.mark.skipif(importlib.util.find_spec("omp4py") is None, reason="omp4py is not installed"),
]


def _mpiexec() -> str:
    found = shutil.which("mpiexec") or shutil.which("mpirun")
    beside = Path(sys.executable).parent / "mpiexec"  # the MPI of a virtual environment is next to its Python
    if found is None and beside.exists():
        found = str(beside)
    if found is None:
        pytest.skip("there is no mpiexec")
    return found


def test_two_mpi_processes_with_openmp_threads_solve_the_system():
    """Each process computes half of the rows with two threads, and the result is the one of the sequential code."""
    run = subprocess.run(  # noqa: S603
        [
            _mpiexec(), "-n", "2", sys.executable, "-m", "omp4py_bench", "run", "jacobi-mpi", "--size", "S",
            "--threads", "1,2", "--repeats", "1", "--backends", "seq,omp4py",
        ],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert "failed" not in run.stdout and "wrong result" not in run.stdout, run.stdout
    assert run.stdout.count("[jacobi-mpi]") == 1, "only the rank 0 prints"
    assert "OMP4Py (py)" in run.stdout
    assert " 2 threads" in run.stdout
