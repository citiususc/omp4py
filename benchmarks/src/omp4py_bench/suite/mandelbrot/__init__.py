"""Mandelbrot: the number of iterations of every point of a grid of the complex plane.

The rows cost very different times (the points inside the set take every iteration, the ones outside leave early), so
it is the typical loop where a dynamic schedule beats a static one. It is measured with both.
"""

from omp4py_bench.core.benchmark import Benchmark

# n: points per side. max_iter: iterations after which a point is inside the set. Each class has four times the points.
_N = {"S": 256, "W": 512, "A": 1024, "B": 2048, "C": 4096}


def _same(a: tuple[int, int], b: tuple[int, int]) -> bool:
    # a point that is on the border of the set can need one iteration more or less if the compiler rounds differently
    return a[1] == b[1] or abs(a[1] - b[1]) <= 1e-4 * max(a[1], 1) and abs(a[0] - b[0]) <= 1e-4 * max(a[0], 1)


def _benchmark(name: str, schedule: str) -> Benchmark:
    return Benchmark(
        name=name,
        title=f"Mandelbrot ({schedule} schedule)",
        description="Escape iterations of an n x n grid of the complex plane: irregular work in the rows of a loop.",
        directives=("parallel for", "reduction(+)", f"schedule({schedule}{', chunk' if schedule == 'dynamic' else ''})"),
        classes={
            size: {"n": n, "max_iter": 500, "schedule": schedule, "chunk": 1 if schedule == "dynamic" else 0}
            for size, n in _N.items()
        },
        meanings={
            "n": "points per side",
            "max_iter": "iterations at most per point",
            "schedule": "loop schedule",
            "chunk": "rows per chunk of the dynamic schedule",
        },
        work=lambda params: params["n"] ** 2 * params["max_iter"],
        same=_same,
        show=lambda result: f"{result[0]:,} iterations, {result[1]:,} points inside",
        package="mandelbrot",
        unsupported={"pyomp": "PyOMP supports schedule(static) only: with a dynamic schedule it stops with a fatal error"} if schedule == "dynamic" else {},
    )


BENCHMARKS = [_benchmark("mandelbrot", "static"), _benchmark("mandelbrot-dynamic", "dynamic")]
