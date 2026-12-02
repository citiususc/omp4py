"""Quad: numerical integration of 50 / (pi * (2500 x^2 + 1)) over [0, 10], a `parallel for` with a `reduction`.

Every iteration costs the same, so the static schedule has nothing to balance. The result is the estimate of the
integral, whose exact value is known.
"""

from omp4py_bench.core.benchmark import Benchmark, close

# n: points of the integration. Every class is four times the work of the one before, except S, which is small
# enough for the sequential version in plain Python.
_N = {"S": 10_000_000, "W": 400_000_000, "A": 1_600_000_000, "B": 6_400_000_000, "C": 25_600_000_000}

_EXACT = 0.49936338107645674464


def _check(result: float, params: dict) -> str | None:
    # the points include both ends of the interval, so the estimate has an error of about 80 / n
    error = abs(result - _EXACT)
    return None if error < 100.0 / params["n"] + 1e-9 else f"the estimate {result!r} is {error:.1e} away from {_EXACT}"


BENCHMARK = Benchmark(
    name="quad",
    title="Quad (numerical integration)",
    description="Estimate of the integral of 50 / (pi * (2500 x^2 + 1)) from 0 to 10: a loop of float operations and "
    "a reduction.",
    directives=("parallel for", "reduction(+)", "schedule(static)"),
    classes={size: {"n": n} for size, n in _N.items()},
    meanings={"n": "points of the integration"},
    work=lambda params: params["n"],
    check=_check,
    same=lambda a, b: close(a, b, 1e-9),
    show=lambda result: f"integral = {result:.12f}",
)
