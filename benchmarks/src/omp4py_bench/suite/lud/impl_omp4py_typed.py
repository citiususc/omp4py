"""LU decomposition with OMP4Py and types: the matrices are 2D memoryviews of doubles and the indices are C integers.

The loop variable `k` of the sequential loop inside the region and the temporaries of the loop bodies are declared
inside the region, so they are private to each thread.
"""

import cython
import numpy as np
from omp4py import omp

from omp4py_bench.core.options import CYTHON, TYPED, compile_enabled


@omp(compile=compile_enabled(), **CYTHON, compiler_args=TYPED)
def _lud(a2, l2, u2):
    n: cython.int = a2.shape[0]
    a: cython.double[:, :] = a2
    l: cython.double[:, :] = l2
    u: cython.double[:, :] = u2

    with omp("parallel"):
        k: cython.int
        for k in range(n):
            with omp("for"):
                for j in range(k, n):
                    t: cython.double = a[k, j]
                    s: cython.int
                    for s in range(k):
                        t -= l[k, s] * u[s, j]
                    u[k, j] = t

            with omp("for"):
                for i in range(k + 1, n):
                    t2: cython.double = a[i, k]
                    s2: cython.int
                    for s2 in range(k):
                        t2 -= l[i, s2] * u[s2, k]
                    l[i, k] = t2 / u[k, k]

            with omp("single"):
                l[k, k] = 1.0


def prepare(inputs: dict) -> dict:
    a = inputs["a"]
    return {"a": a, "l": np.zeros_like(a), "u": np.zeros_like(a)}


def run(state: dict) -> tuple:
    a, l, u = state["a"], state["l"], state["u"]
    _lud(a, l, u)
    return a, l, u
