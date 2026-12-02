"""Pi with PyOMP (Numba). PyOMP only has the static schedule, so there is no dynamic version."""

from numba.openmp import njit
from numba.openmp import openmp_context as openmp


@njit
def _pi(n):
    w = 1.0 / n
    total = 0.0
    with openmp("parallel for reduction(+:total) schedule(static)"):
        for i in range(n):
            x = (i + 0.5) * w
            total += 4.0 / (1.0 + x * x)
    return total * w


def run(state: dict) -> float:
    return _pi(state["n"])
