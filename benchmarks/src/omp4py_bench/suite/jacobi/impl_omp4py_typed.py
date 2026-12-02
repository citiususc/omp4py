"""Jacobi with OMP4Py and types: the matrix and the vectors are `double` memoryviews.

The memoryviews and the counters are declared before the region, so they are shared: the `single` swaps the vectors for
everybody. `sigma` and `j` are declared inside the loop, so they are private. Every sweep starts by taking private
copies of the two memoryviews (`xs`, `xn`), so the inner loop does not read the shared, changing ones. The function
returns the array that holds the last solution (it depends on whether the number of swaps is even).
"""

import cython
import numpy as np
from omp4py import omp

from omp4py_bench.core.options import CYTHON, TYPED, compile_enabled


@omp(compile=compile_enabled(), **CYTHON, compiler_args=TYPED)
def _jacobi(a2, x2, b2, x_new2, iterations: cython.int):
    n: cython.int = x2.shape[0]
    norm: cython.double = 0.0
    last: cython.double = 0.0
    count: cython.int = 0

    a: cython.double[:, :] = a2
    x: cython.double[:] = x2
    b: cython.double[:] = b2
    x_new: cython.double[:] = x_new2

    with omp("parallel"):
        while count < iterations:
            xs: cython.double[:] = x
            xn: cython.double[:] = x_new
            with omp("for reduction(+:norm)"):
                for i in range(n):
                    sigma: cython.double = 0.0
                    j: cython.int
                    for j in range(i):
                        sigma += a[i, j] * xs[j]
                    for j in range(i + 1, n):
                        sigma += a[i, j] * xs[j]
                    xn[i] = (b[i] - sigma) / a[i, i]
                    norm += (xn[i] - xs[i]) * (xn[i] - xs[i])

            omp("barrier")
            with omp("single"):
                x, x_new = x_new, x
                last = norm
                norm = 0.0
                count += 1

    return last


def run(state: dict) -> tuple[np.ndarray, float]:
    n = state["n"]
    x = np.zeros(n)
    x_new = np.empty(n)
    last = _jacobi(state["a"], x, state["b"], x_new, state["iterations"])
    return (x if state["iterations"] % 2 == 0 else x_new), last**0.5
