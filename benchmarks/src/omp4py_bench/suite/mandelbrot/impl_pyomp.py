"""Mandelbrot with PyOMP (Numba). PyOMP only has the static schedule, so there is no dynamic version."""

from numba.openmp import njit
from numba.openmp import openmp_context as openmp


@njit
def _mandelbrot(n, max_iter):
    step = 2.5 / n
    total = 0
    inside = 0
    with openmp("parallel for reduction(+:total, inside) schedule(static)"):
        for py in range(n):
            ci = -1.25 + py * step
            for px in range(n):
                cr = -2.0 + px * step
                zr = 0.0
                zi = 0.0
                it = 0
                while it < max_iter and zr * zr + zi * zi <= 4.0:
                    t = zr * zr - zi * zi + cr
                    zi = 2.0 * zr * zi + ci
                    zr = t
                    it += 1
                total += it
                if it == max_iter:
                    inside += 1
    return total, inside


def run(state: dict) -> tuple[int, int]:
    return _mandelbrot(state["n"], state["max_iter"])
