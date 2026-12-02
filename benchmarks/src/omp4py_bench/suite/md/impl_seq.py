"""Molecular dynamics, sequential reference in plain Python (lists of lists, faster than numpy for scalars)."""

import math

from omp4py_bench.suite.md._common import simulate

_PI_2 = math.pi / 2


def _compute(n, nd, pos, vel, mass, f):
    pot = 0.0
    kin = 0.0
    rij = [0.0] * nd
    for i in range(n):
        fi = f[i]
        pi = pos[i]
        for k in range(nd):
            fi[k] = 0.0
        for j in range(n):
            if i != j:
                pj = pos[j]
                d = 0.0
                for k in range(nd):
                    rij[k] = pi[k] - pj[k]
                    d += rij[k] * rij[k]
                d = math.sqrt(d)
                if d < _PI_2:
                    s = math.sin(d)
                    c = math.cos(d)
                    pot = pot + 0.5 * (s * s)
                    dv = 2 * s * c
                else:
                    pot = pot + 0.5
                    dv = 0.0
                if d == 0:
                    d = 10e-16
                for k in range(nd):
                    fi[k] = fi[k] - rij[k] * dv / d
        vi = vel[i]
        t = 0.0
        for k in range(nd):
            t += vi[k] * vi[k]
        kin = kin + t
    return pot, kin * 0.5 * mass


def _update(n, nd, pos, vel, f, acc, mass, dt):
    rmass = 1.0 / mass
    for i in range(n):
        for k in range(nd):
            pos[i][k] = pos[i][k] + vel[i][k] * dt + 0.5 * dt * dt * acc[i][k]
            vel[i][k] = vel[i][k] + 0.5 * dt * (f[i][k] * rmass + acc[i][k])
            acc[i][k] = f[i][k] * rmass


def prepare(inputs: dict) -> dict:
    n = inputs["n"]
    zeros = [[0.0] * 3 for _ in range(n)]
    return {
        "n": n,
        "steps": inputs["steps"],
        "pos": inputs["pos"].tolist(),
        "vel": [row[:] for row in zeros],
        "acc": [row[:] for row in zeros],
        "force": zeros,
    }


def run(state: dict) -> tuple[float, float, float]:
    return simulate(state, _compute, _update)
