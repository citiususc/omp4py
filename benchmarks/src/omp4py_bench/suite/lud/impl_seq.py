"""LU decomposition, sequential (Doolittle, the same loops as the parallel ones)."""

import numpy as np


def prepare(inputs: dict) -> dict:
    a = inputs["a"]
    return {"a": a, "l": np.zeros_like(a), "u": np.zeros_like(a)}


def run(state: dict) -> tuple:
    a, l, u = state["a"], state["l"], state["u"]
    n = a.shape[0]
    for k in range(n):
        for j in range(k, n):
            t = a[k, j]
            for s in range(k):
                t -= l[k, s] * u[s, j]
            u[k, j] = t
        for i in range(k + 1, n):
            t = a[i, k]
            for s in range(k):
                t -= l[i, s] * u[s, k]
            l[i, k] = t / u[k, k]
        l[k, k] = 1.0
    return a, l, u
