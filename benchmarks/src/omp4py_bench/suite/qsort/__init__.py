"""Qsort: quicksort of an array of random numbers, where each recursive call is a `task`.

The array is partitioned (Lomuto scheme, the pivot is the median of the first, the middle and the last element, which
keeps the halves balanced and so the part that cannot be shared short) and the two halves are sorted by two tasks, but
only while they have more than `limit` elements: the smaller ones are sorted by the thread that finds
them. The kernel sorts in place, so every run starts from a copy of the same array.
"""

import math

import numpy as np

from omp4py_bench.core.benchmark import Benchmark, close

# n: numbers to sort. limit: calls with more than `limit` elements create tasks (n // 128).
# Every class has eight times the numbers of the one before.
_N = {"S": 300_000, "W": 2_400_000, "A": 19_200_000, "B": 153_600_000, "C": 1_228_800_000}


def _make_inputs(params: dict) -> dict:
    return {"array": np.random.default_rng(params["seed"]).random(params["n"]), "limit": params["limit"]}


def _check(result: np.ndarray, params: dict) -> str | None:
    if len(result) != params["n"]:
        return f"the array has {len(result)} elements, not {params['n']}"
    unsorted = np.flatnonzero(result[1:] < result[:-1])
    if len(unsorted):
        return f"the array is not sorted: element {unsorted[0] + 1} is smaller than the one before"
    return None


def _summarize(result: np.ndarray) -> list:
    # the sorted array is the same one for every implementation, whatever the order of the tasks
    return [len(result), float(result.sum()), float(result[0]), float(result[-1])]


def _same(a: list, b: list) -> bool:
    return a[0] == b[0] and all(close(x, y, 1e-9) for x, y in zip(a[1:], b[1:]))


BENCHMARK = Benchmark(
    name="qsort",
    title="Quicksort with tasks",
    description="Quicksort of random numbers where each recursive call is a task, as long as it has enough elements.",
    directives=("parallel", "single", "task"),
    classes={size: {"n": n, "limit": n // 128, "seed": 42} for size, n in _N.items()},
    meanings={"n": "numbers to sort", "limit": "calls with more elements than this create tasks", "seed": "random seed"},
    memory=True,
    work=lambda params: params["n"] * math.log2(params["n"]),
    make_inputs=_make_inputs,
    check=_check,
    summarize=_summarize,
    same=_same,
    show=lambda result: f"{len(result):,} numbers sorted, from {result[0]:.3e} to {result[-1]:.6f}",
    unsupported={
        "pyomp": "PyOMP does not accept clauses in `task` (`if` fails to compile) and its tasks of a recursive function "
        "that works on an array give a wrong result, hang or crash with more than 2 threads"
    },
)
