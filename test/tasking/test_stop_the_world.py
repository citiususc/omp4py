"""The tasks go on while the interpreter stops the world (the garbage collector does it in a free-threaded Python)."""

import gc
import threading

import pytest

from test.helpers import omp_function

FIB = """
@omp
def fib(n):
    if n < 2:
        return n
    a = b = 0
    with omp("task"):
        a = fib(n - 1)
    with omp("task"):
        b = fib(n - 2)
    omp("taskwait")
    return a + b


def f(n):
    result = []
    with omp("parallel num_threads($threads)"):
        with omp("single"):
            result.append(fib(n))
    return result[0]
"""


@pytest.mark.timeout(180)
@pytest.mark.parametrize("threads", [4, 16])
def test_tasks_go_on_while_another_thread_stops_the_world_all_the_time(threads):
    """A thread that collects garbage again and again stops the world while the team waits for its tasks."""
    f = omp_function(FIB, threads=threads)
    stop = threading.Event()

    def collect() -> None:
        while not stop.is_set():
            gc.collect()
            stop.wait(0.001)

    collector = threading.Thread(target=collect, daemon=True)
    collector.start()
    try:
        for _ in range(5):
            assert f(16) == 987
    finally:
        stop.set()
        collector.join()
