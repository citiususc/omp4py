"""Fibonacci with OMP4Py and types. The results fit in 64 bits for the sizes of the classes (fib(49) is 7.8 * 10**9).

`_plain`, the recursion below the cutoff, is declared `cython.ccall`: a C function that calls itself directly. Without
it every call goes through Python (looking the function up and counting references on an object that all the threads
share), which is about 30 times slower with one thread and gets slower with every thread. `@omp` has to be the innermost
decorator.
"""

import cython
from omp4py import omp

from omp4py_bench.core.options import CYTHON, TYPED, compile_enabled


@cython.ccall
@cython.exceptval(check=False)
@omp(compile=compile_enabled(), **CYTHON, compiler_args=TYPED)
def _plain(n: cython.int) -> cython.longlong:
    if n < 2:
        return n
    return _plain(n - 1) + _plain(n - 2)


@omp(compile=compile_enabled(), **CYTHON, compiler_args=TYPED)
def _fib(n: cython.int, cutoff: cython.int) -> cython.longlong:
    if n <= cutoff:
        return _plain(n)
    a: cython.longlong = 0
    b: cython.longlong = 0
    with omp("task"):
        a = _fib(n - 1, cutoff)
    with omp("task"):
        b = _fib(n - 2, cutoff)
    omp("taskwait")
    return a + b


@omp(compile=compile_enabled(), **CYTHON, compiler_args=TYPED)
def _run(n: cython.int, cutoff: cython.int) -> cython.longlong:
    result: cython.longlong = 0
    with omp("parallel"):
        with omp("single"):
            result = _fib(n, cutoff)
    return result


def run(state: dict) -> int:
    return _run(state["n"], state["cutoff"])
