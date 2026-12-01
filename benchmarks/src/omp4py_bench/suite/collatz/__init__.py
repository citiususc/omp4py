"""Longest Collatz chain: the starting number below n whose chain until 1 has the most terms.

The chains have very different lengths, so a dynamic schedule balances the threads better than a static one. The
answer is one number (start and length packed together), which makes it a `reduction(max)` that PyOMP can also do.
It is measured with both schedules.
"""

import math

from omp4py_bench.core.benchmark import Benchmark

# n: the starting numbers are 1 .. n - 1. The work of a class is about ten times the one before.
_N = {"S": 100_000, "W": 1_000_000, "A": 10_000_000, "B": 100_000_000, "C": 1_000_000_000}

_KNOWN = {  # n: (start, terms) from Project Euler 14 and the OEIS A006877
    10_000: (6171, 262),
    100_000: (77031, 351),
    1_000_000: (837799, 525),
    10_000_000: (8400511, 686),
    100_000_000: (63728127, 950),
    1_000_000_000: (670617279, 987),
}


def _check(result: tuple[int, int], params: dict) -> str | None:
    known = _KNOWN.get(params["n"])
    if known is not None and tuple(result) != known:
        return f"the longest chain below {params['n']:,} is {known}, not {tuple(result)}"
    return None


def _benchmark(name: str, schedule: str) -> Benchmark:
    return Benchmark(
        name=name,
        title=f"Longest Collatz chain ({schedule} schedule)",
        description="Starting number below n with the longest Collatz chain: integer work of very uneven size.",
        directives=("parallel for", "reduction(max)", f"schedule({schedule}{', chunk' if schedule == 'dynamic' else ''})"),
        classes={
            size: {"n": n, "schedule": schedule, "chunk": 256 if schedule == "dynamic" else 0} for size, n in _N.items()
        },
        meanings={"n": "starting numbers below n", "schedule": "loop schedule", "chunk": "numbers per chunk (dynamic)"},
        work=lambda params: params["n"] * math.log(params["n"]),
        check=_check,
        show=lambda result: f"start {result[0]:,}, {result[1]} terms",
        package="collatz",
        unsupported={"pyomp": "PyOMP supports schedule(static) only: with a dynamic schedule it stops with a fatal error"} if schedule == "dynamic" else {},
    )


BENCHMARKS = [_benchmark("collatz", "static"), _benchmark("collatz-dynamic", "dynamic")]
