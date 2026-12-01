"""Longest Collatz chain with OMP4Py, without types. One function has both schedules: an `if` chooses the loop."""

from omp4py import omp

from omp4py_bench.core.options import compile_enabled


@omp(compile=compile_enabled())
def _collatz(n, dynamic, chunk):
    best = 0
    if dynamic:
        with omp("parallel for reduction(max:best) schedule(dynamic, chunk)"):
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
                best = max(best, key)
    else:
        with omp("parallel for reduction(max:best) schedule(static)"):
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
                best = max(best, key)
    return 4294967295 - best % 4294967296, best // 4294967296


def run(state: dict) -> tuple[int, int]:
    return _collatz(state["n"], state["schedule"] == "dynamic", state["chunk"])
