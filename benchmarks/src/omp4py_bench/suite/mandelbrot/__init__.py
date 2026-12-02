"""Mandelbrot: the number of iterations of every point of a grid of the complex plane.

The rows cost very different times (the points inside the set take every iteration, the ones outside leave early), so
it is the typical loop where a dynamic schedule beats a static one. It is measured with both.
"""

from omp4py_bench.core.benchmark import Benchmark

# n: points per side. max_iter: iterations after which a point is inside the set. Every class has twice the points per
# side and twice the iterations: about eight times the work of the one before.
_N = {"S": (256, 600), "W": (512, 1200), "A": (1024, 2400), "B": (2048, 4800), "C": (4096, 9600)}


def _same(a: tuple[int, int], b: tuple[int, int]) -> bool:
    # a point that is on the border of the set can need one iteration more or less if the compiler rounds differently
    return a[1] == b[1] or abs(a[1] - b[1]) <= 1e-4 * max(a[1], 1) and abs(a[0] - b[0]) <= 1e-4 * max(a[0], 1)


def _benchmark(name: str, schedule: str) -> Benchmark:
    return Benchmark(
        name=name,
        title=f"Mandelbrot ({schedule} schedule)",
        description="Escape iterations of an n x n grid of the complex plane: irregular work in the rows of a loop.",
        directives=("parallel for", "reduction(+)", f"schedule({schedule}{', chunk' if schedule == 'dynamic' else ''})"),
        fixed={
            "schedule": "it is what tells this benchmark from its static and dynamic versions (see `list`)",
            **({} if schedule == "dynamic" else {"chunk": "it only matters with a dynamic schedule"}),
        },
        classes={
            size: {"n": n, "max_iter": it, "schedule": schedule, "chunk": 1 if schedule == "dynamic" else 0}
            for size, (n, it) in _N.items()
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
