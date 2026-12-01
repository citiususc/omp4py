"""MPI, for the benchmarks that combine it with OpenMP.

`mpi4py` is an optional package (the `mpi` extra). A benchmark that needs it is launched with `mpirun`, one process for
every rank, and all of them run the same command: the rank 0 prints and writes the results, and the size of the problem
(which `--size auto` guesses with the time of each process) is the one that the rank 0 chooses.
"""

from __future__ import annotations

import importlib.util
from typing import Any

__all__ = ["available", "broadcast", "is_root", "rank_and_size"]


def available() -> bool:
    """Tell whether `mpi4py` is installed."""
    return importlib.util.find_spec("mpi4py") is not None


def rank_and_size() -> tuple[int, int]:
    """Give the rank of this process and the number of processes, `(0, 1)` if `mpi4py` is not installed."""
    if not available():
        return 0, 1
    from mpi4py import MPI  # noqa: PLC0415  (it starts MPI: it is imported only when a benchmark needs it)

    return MPI.COMM_WORLD.rank, MPI.COMM_WORLD.size


def is_root() -> bool:
    """Tell whether this process is the rank 0 (the one that prints), or there is no MPI."""
    return rank_and_size()[0] == 0


def broadcast(value: Any) -> Any:
    """Give every process the value that the rank 0 has.

    Args:
        value: The value of this process; only the one of the rank 0 counts.

    Returns:
        The value of the rank 0.
    """
    if not available():
        return value
    from mpi4py import MPI  # noqa: PLC0415

    return MPI.COMM_WORLD.bcast(value, root=0)
