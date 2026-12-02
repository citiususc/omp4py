"""Jacobi with MPI and OMP4Py, without types.

Every rank owns the rows `start` to `end`. In each sweep its threads share those rows (`for reduction(+:norm)`), and a
`single` makes the exchange with the other ranks, once for the rank: the norms are added with an `allreduce` and the
new solution is completed with an `allgatherv`, in which every rank gives its own rows (`IN_PLACE`). Only the thread of
the `single` calls MPI, so the MPI library is never used by two threads at once.
"""

import numpy as np
from mpi4py import MPI
from omp4py import omp

from omp4py_bench.core.options import compile_enabled


@omp(compile=compile_enabled())
def _jacobi(a, x, b, x_new, iterations, start, end, counts, displs):
    n = x.shape[0]
    norm = 0.0
    last = 0.0
    count = 0
    comm = MPI.COMM_WORLD

    with omp("parallel"):
        while count < iterations:
            with omp("for reduction(+:norm)"):
                for i in range(start, end):
                    sigma = 0.0
                    for j in range(i):
                        sigma += a[i][j] * x[j]
                    for j in range(i + 1, n):
                        sigma += a[i][j] * x[j]
                    x_new[i] = (b[i] - sigma) / a[i][i]
                    norm += (x_new[i] - x[i]) * (x_new[i] - x[i])

            with omp("single"):
                comm.Allgatherv(MPI.IN_PLACE, [x_new, counts, displs, MPI.DOUBLE])
                last = comm.allreduce(norm, op=MPI.SUM)
                x, x_new = x_new, x
                norm = 0.0
                count += 1

    return last


def split(n: int) -> tuple[int, int, np.ndarray, np.ndarray]:
    """Give the rows of this rank, and how many rows and from where every rank has (for the `allgatherv`)."""
    ranks = MPI.COMM_WORLD.size
    chunk = -(-n // ranks)
    starts = [min(r * chunk, n) for r in range(ranks)]
    ends = [min(s + chunk, n) for s in starts]
    counts = np.array([e - s for s, e in zip(starts, ends, strict=True)], dtype="i")
    displs = np.array(starts, dtype="i")
    rank = MPI.COMM_WORLD.rank
    return starts[rank], ends[rank], counts, displs


def prepare(inputs: dict) -> dict:
    return inputs


def run(state: dict) -> tuple[np.ndarray, float]:
    n = state["n"]
    start, end, counts, displs = split(n)
    x = np.zeros(n)
    x_new = np.zeros(n)
    last = _jacobi(state["a"], x, state["b"], x_new, state["iterations"], start, end, counts, displs)
    return (x if state["iterations"] % 2 == 0 else x_new), last**0.5
