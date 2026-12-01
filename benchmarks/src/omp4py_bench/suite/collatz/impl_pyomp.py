"""Longest Collatz chain with PyOMP (Numba).

PyOMP does not parse `reduction(max:...)` and only has the static schedule, so every thread keeps its best chain in a
private variable and a `critical` block joins them.
"""

from numba.openmp import njit
from numba.openmp import openmp_context as openmp


@njit
def _collatz(n):
    best = 0
    with openmp("parallel"):
        local = 0
        with openmp("for schedule(static)"):
            for start in range(1, n):
                x = start
                terms = 1
                while x != 1:
                    if x % 2 == 0:
                        x = x // 2
                    else:
                        x = 3 * x + 1
                    terms += 1
                key = terms * 4294967296 + (4294967295 - start)
                if key > local:
                    local = key
        with openmp("critical"):
            if local > best:
                best = local
    return 4294967295 - best % 4294967296, best // 4294967296


def run(state: dict) -> tuple[int, int]:
    return _collatz(state["n"])
