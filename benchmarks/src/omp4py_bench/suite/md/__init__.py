"""Molecular dynamics: particles in a box that push each other, advanced with a velocity-Verlet style integrator.

Every step has two kernels: the forces (`parallel` with a `reduction` of the potential and kinetic energy and a
worksharing `for` over the particles, each one against all the others, so n^2 pairs) and the update of positions,
velocities and accelerations (`parallel for`). The pair potential is `sin(d)^2` for a distance `d` below pi / 2 and the
constant 1 beyond.
"""

from __future__ import annotations

import functools
import math
from typing import Any

import numpy as np

from omp4py_bench.core.benchmark import Benchmark, close
from omp4py_bench.suite.md._common import BOX, ND

# n: particles. steps: time steps. Work: n^2 * steps. Every class has twice the particles and twice the steps: eight times the work of the one before.
_CLASSES = {
    "S": {"n": 300, "steps": 22, "seed": 0},
    "W": {"n": 600, "steps": 45, "seed": 0},
    "A": {"n": 1200, "steps": 90, "seed": 0},
    "B": {"n": 2400, "steps": 180, "seed": 0},
    "C": {"n": 4800, "steps": 360, "seed": 0},
}


@functools.lru_cache(maxsize=1)
def _positions(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).random((n, ND)) * BOX


def _make_inputs(params: dict[str, Any]) -> dict[str, Any]:
    return {"n": params["n"], "steps": params["steps"], "pos": _positions(params["n"], params["seed"])}


def _check(result: tuple[float, float, float], params: dict[str, Any]) -> str | None:
    pot, kin, e0 = result
    if not all(math.isfinite(v) for v in result) or kin < 0.0:
        return f"the energies are not valid numbers (potential {pot}, kinetic {kin})"
    drift = abs(pot + kin - e0) / abs(e0)
    return None if drift < 1e-3 else f"the total energy changed by a fraction {drift:.1e}"


def _summarize(result: tuple[float, float, float]) -> tuple[float, float]:
    return result[0], result[1]


def _same(a: Any, b: Any) -> bool:
    # the energies are sums in a different order in every run, so the last digits change
    return all(close(p, q, 1e-9) for p, q in zip(a, b, strict=True))


BENCHMARK = Benchmark(
    name="md",
    title="Molecular dynamics",
    description="Forces between all the pairs of particles and an integrator step, with energies as reductions.",
    directives=("parallel", "for", "parallel for", "reduction(+)"),
    classes=_CLASSES,
    meanings={"n": "particles", "steps": "time steps", "seed": "random seed"},
    work=lambda params: params["n"] ** 2 * (params["steps"] + 1),
    make_inputs=_make_inputs,
    check=_check,
    summarize=_summarize,
    same=_same,
    show=lambda result: f"potential {result[0]:.9e}, kinetic {result[1]:.9e}",
)
