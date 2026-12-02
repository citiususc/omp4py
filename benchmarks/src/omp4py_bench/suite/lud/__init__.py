"""LUD: LU decomposition (Doolittle, without pivoting) of a square matrix, a `for` loop inside a `parallel` region.

The matrix is the product of a unit lower and an upper triangular matrix, so the decomposition exists and is stable
without pivoting. For each row k the threads compute the row k of U, then the column k of L (each one in a `for` loop)
and one of them sets the diagonal of L (`single`). The result is checked by multiplying L and U back.
"""

import numpy as np

from omp4py_bench.core.benchmark import Benchmark, close

# n: size of the matrix. The work grows with n^3, so every class (n x 1.59) has about four times the work.
_N = {"S": 240, "W": 600, "A": 950, "B": 1500, "C": 2400}


def _make_inputs(params: dict) -> dict:
    n = params["n"]
    gen = np.random.default_rng(params["seed"])
    # the entries are scaled by 1/n so that L and U are well conditioned and the rounding errors do not grow
    lower = np.tril(gen.random((n, n)), -1) / n + np.eye(n)
    upper = np.triu(gen.random((n, n)), 1) / n + np.diag(1.0 + gen.random(n))
    return {"a": lower @ upper}


def _check(result: tuple, params: dict) -> str | None:
    a, lower, upper = result
    if not np.array_equal(np.tril(lower), lower) or not np.array_equal(np.triu(upper), upper):
        return "L is not lower triangular or U is not upper triangular"
    if not np.array_equal(np.diag(lower), np.ones(params["n"])):
        return "the diagonal of L is not one"
    error = float(np.abs(lower @ upper - a).max())
    return None if error < 1e-9 else f"max |L U - A| is {error:.1e}"


def _summarize(result: tuple) -> list:
    _, lower, upper = result
    return [float(lower.sum()), float(upper.sum())]


BENCHMARK = Benchmark(
    name="lud",
    title="LU decomposition",
    description="LU decomposition of a dense matrix: worksharing loops over the rows and columns with a barrier "
    "for every step.",
    directives=("parallel", "for", "single"),
    classes={size: {"n": n, "seed": 0} for size, n in _N.items()},
    meanings={"n": "size of the matrix (n x n)", "seed": "random seed"},
    work=lambda params: params["n"] ** 3,
    make_inputs=_make_inputs,
    check=_check,
    summarize=_summarize,
    same=lambda a, b: all(close(x, y, 1e-9) for x, y in zip(a, b)),
    show=lambda result: f"L and U of a {result[0].shape[0]} x {result[0].shape[0]} matrix",
)
