"""`taskyield`: a scheduling point where the current task lets the thread execute another task.

A task cannot be suspended and resumed in another thread, so the task that is executed runs on top of the current
one and ends before `taskyield` returns. The scheduling constraint of the tied tasks applies, as in `taskwait`:
the thread can only start descendants of the current task. `taskyield` is meant for waiting loops, for example
the one of a task that waits for a lock.
"""

import pytest

from test.helpers import omp_function

TEAM_SIZES = [1, 2, 4]


def test_taskyield_outside_a_parallel_region_returns():
    """A taskyield is only a scheduling point, so outside a parallel region it returns without effect."""
    f = omp_function(
        """
        def f(out):
            omp("taskyield")
            out.append("done")
        """,
    )
    out = []
    f(out)
    assert out == ["done"]


@pytest.mark.parametrize("threads", TEAM_SIZES)
def test_taskyield_without_tasks_returns(threads):
    """A taskyield with no pending tasks returns at once, so it cannot block any thread of the team."""
    f = omp_function(
        """
        def f(out):
            with omp("parallel num_threads($threads)"):
                for _ in range(5):
                    omp("taskyield")
                with omp("critical"):
                    out.append(1)
        """,
        threads=threads,
    )
    out = []
    f(out)
    assert out == [1] * threads


@pytest.mark.parametrize("threads", TEAM_SIZES)
def test_a_task_that_waits_with_taskyield_for_a_child_goes_on(threads):
    """The flag is set by a child of the task that waits: the loop ends because the child is executed, either
    by the thread that yields or by another one."""
    f = omp_function(
        """
        def f():
            result = []
            with omp("parallel num_threads($threads)"):
                with omp("single"):
                    flag = [False]
                    with omp("task"):
                        flag[0] = True
                    while not flag[0]:
                        omp("taskyield")
                    result.append("done")
            return result
        """,
        threads=threads,
    )
    assert f() == ["done"]


@pytest.mark.parametrize("threads", [2, 4])
def test_the_tasks_that_wait_for_a_lock_with_taskyield_all_finish(threads):
    """Tasks that spin on a lock with taskyield let each other run, so all finish without deadlock."""
    f = omp_function(
        """
        def f(n):
            lock = omp_lock_t()
            omp_init_lock(lock)
            total = [0]
            with omp("parallel num_threads($threads)"):
                with omp("single"):
                    for _ in range(n):
                        with omp("task"):
                            while not omp_test_lock(lock):
                                omp("taskyield")
                            total[0] += 1
                            omp_unset_lock(lock)
            omp_destroy_lock(lock)
            return total[0]
        """,
        threads=threads,
    )
    assert f(40) == 40


HOLDING_A_LOCK = """
import threading


@omp
def pair(lock, failures):
    with omp("task"):                         # holds the lock while it yields, waiting for its own child
        lock.acquire()
        flag = [False]
        with omp("task"):
            flag[0] = True
        while not flag[0]:
            omp("taskyield")
        lock.release()
    with omp("task"):                         # unrelated to the task above: it needs the same lock
        if lock.acquire(timeout=1):
            lock.release()
        else:
            with omp("critical"):
                failures.append(1)


def f(pairs):
    lock = threading.Lock()
    failures = []
    with omp("parallel num_threads($threads)"):
        with omp("single"):
            for _ in range(pairs):
                pair(lock, failures)
    return len(failures)
"""


@pytest.mark.parametrize("threads", [2, 4])
def test_the_thread_that_yields_does_not_start_a_task_that_is_not_a_descendant(threads):
    """The same constraint as in `taskwait`: an unrelated task started inside the `taskyield` would wait for a lock
    that the task below it holds."""
    f = omp_function(HOLDING_A_LOCK, threads=threads)
    assert f(6) == 0
