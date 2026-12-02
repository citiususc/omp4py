"""Pi with OMP4Py and types: the annotations let Cython use C integers and doubles in the loop."""

from omp4py import omp

from omp4py_bench.core.options import TYPED, compile_enabled


@omp(compile=compile_enabled(), compiler_args=TYPED)
def _pi(n: int, dynamic: bool, chunk: int) -> float:
    w: float = 1.0 / n
    total: float = 0.0
    if dynamic:
        with omp("parallel for reduction(+:total) firstprivate(w) schedule(dynamic, chunk)"):
            for i in range(n):
                x: float = (i + 0.5) * w
                total += 4.0 / (1.0 + x * x)
    else:
        with omp("parallel for reduction(+:total) firstprivate(w) schedule(static)"):
            for i in range(n):
                x: float = (i + 0.5) * w
                total += 4.0 / (1.0 + x * x)
    return total * w


def run(state: dict) -> float:
    return _pi(state["n"], state["schedule"] == "dynamic", state["chunk"])
