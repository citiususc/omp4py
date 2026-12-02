"""Mandelbrot with OMP4Py and types: the annotations let Cython use C integers and doubles in the loops.

The variables that every thread has of its own (the point, the iteration) are declared inside the loop, so they are
private. One declared before the region would be shared by all the threads.
"""

import cython
from omp4py import omp

from omp4py_bench.core.options import CYTHON, TYPED, compile_enabled


@omp(compile=compile_enabled(), **CYTHON, compiler_args=TYPED)
def _mandelbrot(n: cython.int, max_iter: cython.int, dynamic: bool, chunk: cython.int):
    step: cython.double = 2.5 / n
    total: cython.longlong = 0
    inside: cython.longlong = 0
    if dynamic:
        with omp("parallel for reduction(+:total, inside) schedule(dynamic, chunk)"):
            for py in range(n):
                ci: cython.double = -1.25 + py * step
                for px in range(n):
                    cr: cython.double = -2.0 + px * step
                    zr: cython.double = 0.0
                    zi: cython.double = 0.0
                    t: cython.double
                    it: cython.int = 0
                    while it < max_iter and zr * zr + zi * zi <= 4.0:
                        t = zr * zr - zi * zi + cr
                        zi = 2.0 * zr * zi + ci
                        zr = t
                        it += 1
                    total += it
                    if it == max_iter:
                        inside += 1
    else:
        with omp("parallel for reduction(+:total, inside) schedule(static)"):
            for py in range(n):
                ci: cython.double = -1.25 + py * step
                for px in range(n):
                    cr: cython.double = -2.0 + px * step
                    zr: cython.double = 0.0
                    zi: cython.double = 0.0
                    t: cython.double
                    it: cython.int = 0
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
    return _mandelbrot(state["n"], state["max_iter"], state["schedule"] == "dynamic", state["chunk"])
