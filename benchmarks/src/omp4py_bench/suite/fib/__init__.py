"""Fibonacci: the recursive definition, with a `task` for each of the two calls above a cutoff.

It measures how fast the tasks are created, scheduled and waited for: below `cutoff` the calls are plain recursion,
above it every call creates two tasks and waits for them with `taskwait`. The deeper the cutoff, the more and the
smaller the tasks.
"""

from omp4py_bench.core.benchmark import Benchmark

# n: the number to compute. cutoff: calls with n <= cutoff do not create tasks. The work grows by 1.6 with each n, so
# four more is about seven times the work. Every class has about 1200 tasks (n - cutoff = 14).
_CLASSES = {
    "S": {"n": 36, "cutoff": 22},
    "W": {"n": 40, "cutoff": 26},
    "A": {"n": 44, "cutoff": 30},
    "B": {"n": 48, "cutoff": 34},
    "C": {"n": 52, "cutoff": 38},
}


def _fib(n: int) -> int:
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def _check(result: int, params: dict) -> str | None:
    expected = _fib(params["n"])
    return None if result == expected else f"fib({params['n']}) is {expected}, not {result}"


BENCHMARK = Benchmark(
    name="fib",
    title="Fibonacci with tasks",
    description="Recursive Fibonacci where each call creates two tasks and waits for them: the cost of the tasks.",
    directives=("parallel", "single", "task", "taskwait"),
    classes=_CLASSES,
    meanings={"n": "number to compute", "cutoff": "calls with n <= cutoff are plain recursion"},
    work=lambda params: 1.618 ** params["n"],
    check=_check,
    show=lambda result: f"fib = {result:,}",
)
