"""LU decomposition with PyOMP (Numba)."""

import numpy as np
from numba.openmp import njit
from numba.openmp import openmp_context as openmp


@njit
def _lud(a, l, u):
    n = a.shape[0]
    with openmp("parallel"):
        for k in range(n):
            with openmp("for schedule(static)"):
                for j in range(k, n):
                    t = a[k, j]
                    for s in range(k):
                        t -= l[k, s] * u[s, j]
                    u[k, j] = t

            with openmp("for schedule(static)"):
                for i in range(k + 1, n):
                    t2 = a[i, k]
                    for s2 in range(k):
                        t2 -= l[i, s2] * u[s2, k]
                    l[i, k] = t2 / u[k, k]

            with openmp("single"):
                l[k, k] = 1.0


def prepare(inputs: dict) -> dict:
    a = inputs["a"]
    return {"a": a, "l": np.zeros_like(a), "u": np.zeros_like(a)}


def run(state: dict) -> tuple:
    a, l, u = state["a"], state["l"], state["u"]
    _lud(a, l, u)
    return a, l, u
