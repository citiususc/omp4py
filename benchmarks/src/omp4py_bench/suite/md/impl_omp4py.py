"""Molecular dynamics with OMP4Py, without types.

The whole simulation is ONE parallel region: the time steps are a loop inside it, and every step has a worksharing `for`
for the update, a `single` that clears the energies and a `for reduction(+:pot, kin)` for the forces. The team of
threads is created once and the steps only pay a barrier each, as in a C program. (Opening a region for every kernel of
every step, as an earlier version did, costs the creation of the threads 200 times: see the report of scalability.) The
scalars of a pair (`d`, `s`, `c`, `dv`) are assigned inside the loop, so they are private, and `rij` is created inside
the region.
"""

import math

import numpy as np
from omp4py import omp

from omp4py_bench.core.options import compile_enabled
from omp4py_bench.suite.md._common import DT, MASS, ND

_PI_2 = math.pi / 2


@omp(compile=compile_enabled())
def _simulate(n, nd, steps, mass, dt, pos, vel, f, acc):
    pi_2 = _PI_2
    rmass = 1.0 / mass
    pot = 0.0
    kin = 0.0
    start = 0.0
    with omp("parallel"):
        rij = np.empty(nd)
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
                            d = 0.0
                            for k in range(nd):
                                rij[k] = pos[i, k] - pos[j, k]
                                d += rij[k] * rij[k]
                            d = math.sqrt(d)
                            s = 0.0
                            c = 0.0
                            dv = 0.0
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
                                f[i, k] = f[i, k] - rij[k] * dv / d
                    t = 0.0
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
