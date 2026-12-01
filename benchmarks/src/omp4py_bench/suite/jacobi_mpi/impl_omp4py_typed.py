"""Jacobi with MPI and OMP4Py and types: the matrix and the vectors are `double` memoryviews.

The same program as `impl_omp4py`, with the memoryviews that Cython can use in C. The memoryviews are what the loop
reads and writes; MPI needs the arrays, so `x` and `x_new` are the memoryviews of the arrays `first` and `second`, and
the `single` that exchanges the rows works on the array that the memoryview `x_new` is a view of. After the swap, the
roles change.
"""

import cython
import numpy as np
from mpi4py import MPI
from omp4py import omp

from omp4py_bench.core.options import CYTHON, TYPED, compile_enabled
from omp4py_bench.suite.jacobi_mpi.impl_omp4py import split


@omp(compile=compile_enabled(), **CYTHON, compiler_args=TYPED)
def _jacobi(a2, first, b2, second, iterations: cython.int, start: cython.int, end: cython.int, counts, displs):
    n: cython.int = first.shape[0]
    norm: cython.double = 0.0
    last: cython.double = 0.0
    count: cython.int = 0
    comm = MPI.COMM_WORLD

    a: cython.double[:, :] = a2
    b: cython.double[:] = b2
    x: cython.double[:] = first
    x_new: cython.double[:] = second

    with omp("parallel"):
        while count < iterations:
            xs: cython.double[:] = x
            xn: cython.double[:] = x_new
            with omp("for reduction(+:norm)"):
                for i in range(start, end):
                    sigma: cython.double = 0.0
                    j: cython.int
                    for j in range(i):
                        sigma += a[i, j] * xs[j]
                    for j in range(i + 1, n):
                        sigma += a[i, j] * xs[j]
                    xn[i] = (b[i] - sigma) / a[i, i]
                    norm += (xn[i] - xs[i]) * (xn[i] - xs[i])

            with omp("single"):
                # the array of the memoryview `x_new` is `second` in the even sweeps and `first` in the odd ones
                comm.Allgatherv(MPI.IN_PLACE, [second if count % 2 == 0 else first, counts, displs, MPI.DOUBLE])
                last = comm.allreduce(norm, op=MPI.SUM)
                x, x_new = x_new, x
                norm = 0.0
                count += 1

    return last


def prepare(inputs: dict) -> dict:
    return inputs


def run(state: dict) -> tuple[np.ndarray, float]:
    n = state["n"]
    start, end, counts, displs = split(n)
    first = np.zeros(n)
    second = np.zeros(n)
    last = _jacobi(state["a"], first, state["b"], second, state["iterations"], start, end, counts, displs)
    return (first if state["iterations"] % 2 == 0 else second), last**0.5
