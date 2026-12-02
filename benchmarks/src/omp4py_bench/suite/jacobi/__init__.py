"""Jacobi: iterations that solve A x = b for a dense, diagonally dominant matrix.

Every iteration is a worksharing `for` over the rows with a `reduction` of the norm of the change, a `barrier` and a
`single` that swaps the two vectors. The number of iterations is fixed (the same for every implementation), so the time
does not depend on how a reduction summed the norm; the solution is bit by bit the same with any number of threads
because every row is computed in order by one thread.
"""

from __future__ import annotations

import functools
import math
from typing import Any

import numpy as np

from omp4py_bench.core.benchmark import Benchmark, close

# n: unknowns. iterations: Jacobi sweeps. Work: n^2 * iterations (eight times per class: twice the unknowns and twice the sweeps).
_CLASSES = {
    "S": {"n": 300, "iterations": 320, "seed": 0},
    "W": {"n": 1000, "iterations": 230, "seed": 0},
    "A": {"n": 2000, "iterations": 460, "seed": 0},
    "B": {"n": 4000, "iterations": 920, "seed": 0},
    "C": {"n": 8000, "iterations": 1840, "seed": 0},
}

# The diagonal is this factor times the sum of the other entries of its row: the iteration converges like
# (1 / DOMINANCE)^k.
DOMINANCE = 1.5


@functools.lru_cache(maxsize=1)
def _system(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """The matrix and the right-hand side. They are cached, so `check` does not build them again."""
    gen = np.random.default_rng(seed)
    a = gen.random((n, n))
    b = gen.random(n)
    diagonal = np.arange(n)
    a[diagonal, diagonal] += DOMINANCE * (a.sum(axis=1) - a[diagonal, diagonal])
    return a, b


def _make_inputs(params: dict[str, Any]) -> dict[str, Any]:
    a, b = _system(params["n"], params["seed"])
    return {"n": params["n"], "iterations": params["iterations"], "a": a, "b": b}


def _check(result: tuple[np.ndarray, float], params: dict[str, Any]) -> str | None:
    a, b = _system(params["n"], params["seed"])
    x = np.asarray(result[0])
    residual = float(np.linalg.norm(b - a @ x) / np.linalg.norm(b))
    if not math.isfinite(residual) or residual > 1e-8:
        return f"the relative residual of the solution is {residual:.1e}"
    return None


def _summarize(result: tuple[np.ndarray, float]) -> tuple[float, float]:
    x = np.asarray(result[0])
    return float(x.sum()), float(np.dot(x, x))


def _same(a: Any, b: Any) -> bool:
    return all(close(p, q, 1e-9) for p, q in zip(a, b, strict=True))


BENCHMARK = Benchmark(
    name="jacobi",
    title="Jacobi",
    description="Jacobi iterations for a dense linear system: a parallel loop over rows with a reduction, per iteration.",
    directives=("parallel", "for", "reduction(+)", "barrier", "single"),
    classes=_CLASSES,
    meanings={"n": "unknowns", "iterations": "Jacobi sweeps (fixed)", "seed": "random seed"},
    work=lambda params: params["n"] ** 2 * params["iterations"],
    make_inputs=_make_inputs,
    check=_check,
    summarize=_summarize,
    same=_same,
    show=lambda result: f"sum(x) = {_summarize(result)[0]:.9f}, last change = {result[1]:.2e}",
    notes="`jacobi-mpi` is the same program with MPI between processes and OpenMP inside each one.",
)
