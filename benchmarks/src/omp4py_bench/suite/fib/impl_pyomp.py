"""Fibonacci with PyOMP (Numba).

`taskwait` has to be written as a block (`with openmp("taskwait"): pass`): PyOMP crashes with a call, and it does not
accept variables in the clauses (`task if(depth < 3)`), so the cutoff is made with a plain `if`, as in the other
implementations.
"""

from numba.openmp import njit
from numba.openmp import openmp_context as openmp


@njit
def _plain(n):
    if n < 2:
        return n
    return _plain(n - 1) + _plain(n - 2)


@njit
def _fib(n, cutoff):
    if n <= cutoff:
        return _plain(n)
    a = 0
    b = 0
    with openmp("task"):
        a = _fib(n - 1, cutoff)
    with openmp("task"):
        b = _fib(n - 2, cutoff)
    with openmp("taskwait"):
        pass
    return a + b


@njit
def _run(n, cutoff):
    result = 0
    with openmp("parallel"):
        with openmp("single"):
            result = _fib(n, cutoff)
    return result


def run(state: dict) -> int:
    return _run(state["n"], state["cutoff"])
