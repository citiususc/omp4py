"""Quad with PyOMP (Numba). The integrand is an `@njit` function that Numba inlines in the loop."""

import math

from numba.openmp import njit
from numba.openmp import openmp_context as openmp


@njit
def _f(x):
    return 50.0 / (math.pi * (2500.0 * x * x + 1.0))


@njit
def _quad(n, a, b):
    total = 0.0
    with openmp("parallel for reduction(+:total) schedule(static)"):
        for i in range(n):
            x = ((n - i - 1) * a + i * b) / (n - 1)
            total = total + _f(x)
    return (b - a) * total / n


def run(state: dict) -> float:
    return _quad(state["n"], 0.0, 10.0)
