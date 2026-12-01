"""Jacobi, sequential reference in plain Python. It works on lists of rows, which are faster than numpy for scalars."""

import math

import numpy as np


def prepare(inputs: dict) -> dict:
    return {**inputs, "a": inputs["a"].tolist(), "b": inputs["b"].tolist()}


def run(state: dict) -> tuple[np.ndarray, float]:
    a = state["a"]
    b = state["b"]
    n = state["n"]
    x = [0.0] * n
    x_new = [0.0] * n
    norm = 0.0
    for _ in range(state["iterations"]):
        norm = 0.0
        for i in range(n):
            row = a[i]
            sigma = 0.0
            for j in range(i):
                sigma += row[j] * x[j]
            for j in range(i + 1, n):
                sigma += row[j] * x[j]
            x_new[i] = (b[i] - sigma) / row[i]
            norm += (x_new[i] - x[i]) * (x_new[i] - x[i])
        x, x_new = x_new, x
    return np.array(x), math.sqrt(norm)
