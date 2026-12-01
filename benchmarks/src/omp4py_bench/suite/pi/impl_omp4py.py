"""Pi with OMP4Py, without types. One function has both schedules: an `if` chooses the loop."""

from omp4py import omp

from omp4py_bench.core.options import compile_enabled


@omp(compile=compile_enabled())
def _pi(n, dynamic, chunk):
    w = 1.0 / n
    total = 0.0
    if dynamic:
        with omp("parallel for reduction(+:total) firstprivate(w) schedule(dynamic, chunk)"):
            for i in range(n):
                x = (i + 0.5) * w
                total += 4.0 / (1.0 + x * x)
    else:
        with omp("parallel for reduction(+:total) firstprivate(w) schedule(static)"):
            for i in range(n):
                x = (i + 0.5) * w
                total += 4.0 / (1.0 + x * x)
    return total * w


def run(state: dict) -> float:
    return _pi(state["n"], state["schedule"] == "dynamic", state["chunk"])
