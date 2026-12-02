"""Quad, sequential."""

import math

_A = 0.0
_B = 10.0


def run(state: dict) -> float:
    n = state["n"]
    total = 0.0
    for i in range(n):
        x = ((n - i - 1) * _A + i * _B) / (n - 1)
        total += 50.0 / (math.pi * (2500.0 * x * x + 1.0))
    return (_B - _A) * total / n
