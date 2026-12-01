"""Jacobi with PyOMP (Numba): a `parallel` region with a `for reduction(+:norm)`, a `barrier` and a `single`."""

import math

import numpy as np
from numba.openmp import njit
from numba.openmp import openmp_context as openmp


@njit
def _jacobi(a, x, b, iterations):
    n = x.shape[0]
    x_new = np.empty(n)
    norm = 0.0
    last = 0.0

    with openmp("parallel"):
        for it in range(iterations):
            with openmp("for reduction(+:norm)"):
                for i in range(n):
                    sigma = 0.0
                    for j in range(i):
                        sigma += a[i, j] * x[j]
                    for j in range(i + 1, n):
                        sigma += a[i, j] * x[j]
                    x_new[i] = (b[i] - sigma) / a[i, i]
                    norm += (x_new[i] - x[i]) * (x_new[i] - x[i])

            with openmp("barrier"):
                pass
            with openmp("single"):
                x, x_new = x_new, x
                last = norm
                norm = 0.0

    return x, last


def run(state: dict) -> tuple[np.ndarray, float]:
    x, last = _jacobi(state["a"], np.zeros(state["n"]), state["b"], state["iterations"])
    return x, math.sqrt(last)
