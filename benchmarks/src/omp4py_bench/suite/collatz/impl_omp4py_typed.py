"""Longest Collatz chain with OMP4Py and types. The values reach 10**13, so they are 64-bit integers (`cython.longlong`:
a C `long` has 32 bits in Windows)."""

import cython
from omp4py import omp

from omp4py_bench.core.options import CYTHON, TYPED, compile_enabled


@omp(compile=compile_enabled(), **CYTHON, compiler_args=TYPED)
def _collatz(n: cython.longlong, dynamic: bool, chunk: cython.int):
    best: cython.longlong = 0
    if dynamic:
        with omp("parallel for reduction(max:best) schedule(dynamic, chunk)"):
            for start in range(1, n):
                x: cython.longlong = start
                terms: cython.longlong = 1
                while x != 1:
                    if x % 2 == 0:
                        x = x // 2
                    else:
                        x = 3 * x + 1
                    terms += 1
                key: cython.longlong = terms * 4294967296 + (4294967295 - start)
                best = max(best, key)
    else:
        with omp("parallel for reduction(max:best) schedule(static)"):
            for start in range(1, n):
                x: cython.longlong = start
                terms: cython.longlong = 1
                while x != 1:
                    if x % 2 == 0:
                        x = x // 2
                    else:
                        x = 3 * x + 1
                    terms += 1
                key: cython.longlong = terms * 4294967296 + (4294967295 - start)
                best = max(best, key)
    return 4294967295 - best % 4294967296, best // 4294967296


def run(state: dict) -> tuple[int, int]:
    return _collatz(state["n"], state["schedule"] == "dynamic", state["chunk"])
