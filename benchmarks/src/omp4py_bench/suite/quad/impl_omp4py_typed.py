"""Quad with OMP4Py and types: the integrand is written in the loop, so there is no call and Cython uses C doubles."""

import cython
from omp4py import omp

from omp4py_bench.core.options import CYTHON, TYPED, compile_enabled


@omp(compile=compile_enabled(), **CYTHON, compiler_args=TYPED)
def _quad(n: cython.longlong, a: cython.double, b: cython.double) -> cython.double:
    total: cython.double = 0.0
    pi: cython.double = 3.141592653589793
    with omp("parallel for reduction(+:total) schedule(static)"):
        for i in range(n):
            x: cython.double = ((n - i - 1) * a + i * b) / (n - 1)
            total += 50.0 / (pi * (2500.0 * x * x + 1.0))
    return (b - a) * total / n


def run(state: dict) -> float:
    return _quad(state["n"], 0.0, 10.0)
