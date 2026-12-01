"""Mandelbrot with OMP4Py, without types. One function has both schedules: an `if` chooses the loop."""

from omp4py import omp

from omp4py_bench.core.options import compile_enabled


@omp(compile=compile_enabled())
def _mandelbrot(n, max_iter, dynamic, chunk):
    step = 2.5 / n
    total = 0
    inside = 0
    if dynamic:
        with omp("parallel for reduction(+:total, inside) schedule(dynamic, chunk)"):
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
    else:
        with omp("parallel for reduction(+:total, inside) schedule(static)"):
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
    return _mandelbrot(state["n"], state["max_iter"], state["schedule"] == "dynamic", state["chunk"])
