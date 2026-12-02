"""Pi: a Riemann sum of 4 / (1 + x^2) over [0, 1], a `parallel for` with a `reduction`.

It is measured twice, with a static and with a dynamic schedule. The iterations cost the same, so the static one has
no imbalance to fix, but the dynamic one is often faster in a machine that is not only used by the benchmark.
"""

import math

from omp4py_bench.core.benchmark import Benchmark, close

# n: iterations. Every class is about eight times the work of the one before.
_N = {"S": 16_000_000, "W": 128_000_000, "A": 1_000_000_000, "B": 8_000_000_000, "C": 64_000_000_000}


def _check(result: float, params: dict) -> str | None:
    error = abs(result - math.pi)
    return None if error < 1e-8 else f"the estimate {result!r} is {error:.1e} away from pi"


def _benchmark(name: str, schedule: str) -> Benchmark:
    return Benchmark(
        name=name,
        title=f"Pi ({schedule} schedule)",
        description="Riemann sum of 4 / (1 + x^2) over [0, 1]: a loop of simple float operations and a reduction.",
        directives=("parallel for", "reduction(+)", f"schedule({schedule}{', chunk' if schedule == 'dynamic' else ''})"),
        fixed={
            "schedule": "it is what tells this benchmark from its static and dynamic versions (see `list`)",
            **({} if schedule == "dynamic" else {"chunk": "it only matters with a dynamic schedule"}),
        },
        classes={size: {"n": n, "schedule": schedule, "chunk": 4096} for size, n in _N.items()},
        meanings={"n": "iterations", "schedule": "loop schedule", "chunk": "chunk size of the dynamic schedule"},
        work=lambda params: params["n"],
        check=_check,
        same=lambda a, b: close(a, b, 1e-9),
        show=lambda result: f"pi = {result:.12f}",
        package="pi",
        unsupported={"pyomp": "PyOMP supports schedule(static) only: with a dynamic schedule it stops with a fatal error"} if schedule == "dynamic" else {},
    )


BENCHMARKS = [_benchmark("pi", "static"), _benchmark("pi-dynamic", "dynamic")]
