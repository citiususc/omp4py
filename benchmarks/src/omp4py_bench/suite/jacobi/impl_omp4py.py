"""Jacobi with OMP4Py, without types.

`x`, `x_new`, `norm` and the counter are declared before the region, so they are shared: the `single` swaps the vectors
for everybody. `sigma` is assigned inside the loop, so every thread has its own.
"""

import math

import numpy as np
from omp4py import omp

from omp4py_bench.core.options import compile_enabled


@omp(compile=compile_enabled())
def _jacobi(a, x, b, iterations):
    n = x.shape[0]
    x_new = np.empty(n)
    norm = 0.0
    last = 0.0
    count = 0

    with omp("parallel"):
        while count < iterations:
            with omp("for reduction(+:norm)"):
                for i in range(n):
                    sigma = 0.0
                    for j in range(i):
                        sigma += a[i, j] * x[j]
                    for j in range(i + 1, n):
                        sigma += a[i, j] * x[j]
                    x_new[i] = (b[i] - sigma) / a[i, i]
                    norm += (x_new[i] - x[i]) * (x_new[i] - x[i])

            omp("barrier")
            with omp("single"):
                x, x_new = x_new, x
                last = norm
                norm = 0.0
                count += 1

    return x, last


def run(state: dict) -> tuple[np.ndarray, float]:
    x, last = _jacobi(state["a"], np.zeros(state["n"]), state["b"], state["iterations"])
    return x, math.sqrt(last)
