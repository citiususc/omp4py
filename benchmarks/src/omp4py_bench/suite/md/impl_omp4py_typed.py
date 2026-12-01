"""Molecular dynamics with OMP4Py and types: `double` memoryviews, C integers and the C math library.

The whole simulation is ONE parallel region: the time steps are a loop inside it, and every step has a worksharing
`for` for the update, a `single` that clears the energies and a `for reduction(+:pot, kin)` for the forces. The team of
threads is created once and the steps only pay a barrier each, as in a C program. (Opening a region for every kernel of
every step, as an earlier version did, costs the creation of the threads 200 times: see the report of scalability.)

The `cython_import` modifier changes the `math` that the function uses into the `cimport` of the C math library, so
`sin`, `cos` and `sqrt` are C calls. The scalars of a pair are declared inside the loop, so they are private.
"""

import math

import cython
import numpy as np
from omp4py import omp

from omp4py_bench.core.options import TYPED, compile_enabled
from omp4py_bench.suite.md._common import DT, MASS, ND

_PI_2 = math.pi / 2


@omp(compile=compile_enabled(), modifiers={"cython_import": True}, compiler_args=TYPED)
def _simulate(
    n: cython.int, nd: cython.int, steps: cython.int, mass: cython.double, dt: cython.double, pos2, vel2, f2, acc2,
):
    pi_2: cython.double = _PI_2
    rmass: cython.double = 1.0 / mass
    pot: cython.double = 0.0
    kin: cython.double = 0.0
    start: cython.double = 0.0

    pos: cython.double[:, :] = pos2
    vel: cython.double[:, :] = vel2
    f: cython.double[:, :] = f2
    acc: cython.double[:, :] = acc2
    with omp("parallel"):
        rij = np.empty(nd)
        rij_v: cython.double[:] = rij
        for step in range(steps + 1):
            if step > 0:
                with omp("for"):
                    for i in range(n):
                        for k in range(nd):
                            pos[i, k] = pos[i, k] + vel[i, k] * dt + 0.5 * dt * dt * acc[i, k]
                            vel[i, k] = vel[i, k] + 0.5 * dt * (f[i, k] * rmass + acc[i, k])
                            acc[i, k] = f[i, k] * rmass
            with omp("single"):
                pot = 0.0
                kin = 0.0
            with omp("for reduction(+:pot, kin)"):
                for i in range(n):
                    for k in range(nd):
                        f[i, k] = 0.0
                    for j in range(n):
                        if i != j:
                            d: cython.double = 0.0
                            for k in range(nd):
                                rij_v[k] = pos[i, k] - pos[j, k]
                                d += rij_v[k] * rij_v[k]
                            d = math.sqrt(d)
                            s: cython.double = 0.0
                            c: cython.double = 0.0
                            dv: cython.double = 0.0
                            if d < pi_2:
                                s = math.sin(d)
                                c = math.cos(d)
                                pot = pot + 0.5 * (s * s)
                                dv = 2 * s * c
                            else:
                                pot = pot + 0.5
                            if d == 0:
                                d = 10e-16
                            for k in range(nd):
                                f[i, k] = f[i, k] - rij_v[k] * dv / d
                    t: cython.double = 0.0
                    for k in range(nd):
                        t += vel[i, k] * vel[i, k]
                    kin = kin + t
            if step == 0:
                with omp("single"):
                    start = pot + kin * 0.5 * mass
    return pot, kin * 0.5 * mass, start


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
    return _simulate(state["n"], ND, state["steps"], MASS, DT, state["pos"], state["vel"], state["force"], state["acc"])
