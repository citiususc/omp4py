"""Quad with OMP4Py, without types. The function of the integrand is also compiled, as it is called in the hot loop."""

import math

from omp4py import omp

from omp4py_bench.core.options import compile_enabled


@omp(compile=compile_enabled())
def _f(x):
    return 50.0 / (math.pi * (2500.0 * x * x + 1.0))


@omp(compile=compile_enabled())
def _quad(n, a, b):
    total = 0.0
    with omp("parallel for reduction(+:total) schedule(static)"):
        for i in range(n):
            x = ((n - i - 1) * a + i * b) / (n - 1)
            total = total + _f(x)
    return (b - a) * total / n


def run(state: dict) -> float:
    return _quad(state["n"], 0.0, 10.0)
