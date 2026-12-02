"""Fibonacci with OMP4Py, without types."""

from omp4py import omp

from omp4py_bench.core.options import compile_enabled


@omp(compile=compile_enabled())
def _plain(n):
    if n < 2:
        return n
    return _plain(n - 1) + _plain(n - 2)


@omp(compile=compile_enabled())
def _fib(n, cutoff):
    if n <= cutoff:
        return _plain(n)
    a = 0
    b = 0
    with omp("task"):
        a = _fib(n - 1, cutoff)
    with omp("task"):
        b = _fib(n - 2, cutoff)
    omp("taskwait")
    return a + b


@omp(compile=compile_enabled())
def _run(n, cutoff):
    result = 0
    with omp("parallel"):
        with omp("single"):
            result = _fib(n, cutoff)
    return result


def run(state: dict) -> int:
    return _run(state["n"], state["cutoff"])
