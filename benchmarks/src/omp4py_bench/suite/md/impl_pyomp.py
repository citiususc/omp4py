"""Molecular dynamics with PyOMP (Numba): `parallel reduction(+:pot, kin)` with a `for`, and a `parallel for`.

PyOMP keeps its threads between regions (a region costs about a microsecond), so the two kernels of every step open a
region each, as the original program did. The OMP4Py versions put the whole simulation in one region instead (see them).
A version of PyOMP with the whole simulation in one region fails with `ZeroDivisionError`: the variables of the pair
are not kept private when the region is that large.
"""

import math

import numpy as np
from numba.openmp import njit
from numba.openmp import openmp_context as openmp

from omp4py_bench.suite.md._common import simulate

_PI_2 = math.pi / 2


@njit
def _v(x):
    if x < _PI_2:
        s = math.sin(x)
        return s * s
    return 1.0


@njit
def _dv(x):
    if x < _PI_2:
        return 2 * math.sin(x) * math.cos(x)
    return 0.0


@njit
def _compute(n, nd, pos, vel, mass, f):
    pot = 0.0
    kin = 0.0

    with openmp("parallel reduction(+:pot, kin)"):
        rij = np.empty(nd)
        with openmp("for"):
            for i in range(n):
                for k in range(nd):
                    f[i, k] = 0.0
                for j in range(n):
                    if i != j:
                        d = 0.0
                        for k in range(nd):
                            rij[k] = pos[i, k] - pos[j, k]
                            d += rij[k] * rij[k]
                        d = math.sqrt(d)

                        pot = pot + 0.5 * _v(d)
                        if d == 0:
                            d = 10e-16
                        dv = _dv(d)
                        for k in range(nd):
                            f[i, k] = f[i, k] - rij[k] * dv / d

                t = 0.0
                for k in range(nd):
                    t += vel[i, k] * vel[i, k]
                kin = kin + t
    return pot, kin * 0.5 * mass


@njit
def _update(n, nd, pos, vel, f, acc, mass, dt):
    rmass = 1.0 / mass
    with openmp("parallel for"):
        for i in range(n):
            for k in range(nd):
                pos[i, k] = pos[i, k] + vel[i, k] * dt + 0.5 * dt * dt * acc[i, k]
                vel[i, k] = vel[i, k] + 0.5 * dt * (f[i, k] * rmass + acc[i, k])
                acc[i, k] = f[i, k] * rmass


def prepare(inputs: dict) -> dict:
    n = inputs["n"]
    return {
        "n": n,
        "steps": inputs["steps"],
        "pos": inputs["pos"].copy(),
        "vel": np.zeros((n, 3)),
        "acc": np.zeros((n, 3)),
        "force": np.zeros((n, 3)),
    }


def run(state: dict) -> tuple[float, float, float]:
    return simulate(state, _compute, _update)
