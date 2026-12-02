"""A function that only exists to find out whether OMP4Py can compile code on this machine."""

from omp4py import omp  # noqa: I001  (needs OMP4Py: it is imported only when it is installed)

from omp4py_bench.core.options import compile_enabled


@omp(compile=compile_enabled())
def probe(n: int) -> int:
    total: int = 0
    with omp("parallel for reduction(+:total)"):
        for i in range(n):
            total += i
    return total
