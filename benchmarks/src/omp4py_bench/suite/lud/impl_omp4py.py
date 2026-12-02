"""LU decomposition with OMP4Py, without types.

The temporary `t` is created inside the loop bodies, so it is private to each thread.
"""

import numpy as np
from omp4py import omp

from omp4py_bench.core.options import compile_enabled


@omp(compile=compile_enabled())
def _lud(a, l, u):
    n = a.shape[0]
    with omp("parallel"):
        for k in range(n):
            with omp("for"):
                for j in range(k, n):
                    t = a[k, j]
                    for s in range(k):
                        t -= l[k, s] * u[s, j]
                    u[k, j] = t

            with omp("for"):
                for i in range(k + 1, n):
                    t = a[i, k]
                    for s in range(k):
                        t -= l[i, s] * u[s, k]
                    l[i, k] = t / u[k, k]

            with omp("single"):
                l[k, k] = 1.0


def prepare(inputs: dict) -> dict:
    a = inputs["a"]
    return {"a": a, "l": np.zeros_like(a), "u": np.zeros_like(a)}


def run(state: dict) -> tuple:
    a, l, u = state["a"], state["l"], state["u"]
    _lud(a, l, u)
    return a, l, u
