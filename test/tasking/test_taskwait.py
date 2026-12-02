"""`taskwait`: the current task waits for the tasks that it created.

When `taskwait` returns, every child of the current task has finished, so its results can be used. While the task
waits, its thread executes tasks, but the standard only lets it start descendants of the waiting task (the tied
task scheduling constraint): the task that starts goes on top of the waiting one in the stack of the thread, so an
unrelated task could need a lock that the waiting task holds and the program would never go on.
"""

import pytest

from test.helpers import omp_function

TEAM_SIZES = [1, 2, 4]


@pytest.mark.parametrize("threads", TEAM_SIZES)
def test_taskwait_waits_for_the_children(threads):
    """The children take some time, so a `taskwait` that did not wait would see them unfinished."""
    f = omp_function(
        """
        from time import sleep


        @omp
        def create(done):
            with omp("task"):
                sleep(0.01)
                with omp("critical"):
                    done.append(1)


        def f():
            done = []
            seen = []
            with omp("parallel num_threads($threads)"):
                with omp("single"):
                    for _ in range(8):
                        create(done)
                    omp("taskwait")
                    seen.append(len(done))
            return seen
        """,
        threads=threads,
    )
    assert f() == [8]


@pytest.mark.parametrize("threads", TEAM_SIZES)
def test_the_result_of_a_child_is_ready_after_taskwait(threads):
    """After taskwait the creator sees the values written by its child tasks, because they have completed."""
    f = omp_function(
        """
        def f():
            result = []
            with omp("parallel num_threads($threads)"):
                with omp("single"):
                    a = 0
                    b = 0
                    with omp("task"):
                        a = 20
                    with omp("task"):
                        b = 22
                    omp("taskwait")
                    result.append(a + b)
            return result
        """,
        threads=threads,
    )
    assert f() == [42]


@pytest.mark.parametrize("threads", TEAM_SIZES)
def test_a_task_waits_for_its_own_children_only_after_they_are_created(threads):
    """Tasks that wait inside tasks: the Fibonacci recursion needs a right `taskwait` in every call."""
    f = omp_function(
        """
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
        """,
        threads=threads,
    )
    assert f(14) == 377


@pytest.mark.parametrize("threads", TEAM_SIZES)
def test_a_full_tree_with_a_taskwait_in_every_node(threads):
    """A taskwait in every node of a task tree returns once the children are done, without deadlock."""
    f = omp_function(
        """
        @omp
        def size(depth):
            if depth == 0:
                return 1
            left = right = 0
            with omp("task"):
                left = size(depth - 1)
            with omp("task"):
                right = size(depth - 1)
            omp("taskwait")
            return 1 + left + right


        def f(depth):
            result = []
            with omp("parallel num_threads($threads)"):
                with omp("single"):
                    result.append(size(depth))
            return result[0]
        """,
        threads=threads,
    )
    assert f(8) == 2**9 - 1


@pytest.mark.parametrize("threads", [2, 4])
def test_every_thread_can_wait_for_its_own_tasks(threads):
    """Each thread waits only for its own children, so the recursion is right for any team size."""
    f = omp_function(
        """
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


        def f(results):
            with omp("parallel num_threads($threads)"):
                value = fib(11)
                with omp("critical"):
                    results.append(value)
        """,
        threads=threads,
    )
    results = []
    f(results)
    assert results == [89] * threads


def test_taskwait_without_tasks_returns():
    """A taskwait with no child tasks, in or out of a region, returns at once and does not block."""
    f = omp_function(
        """
        def f(out):
            omp("taskwait")
            with omp("parallel num_threads(3)"):
                omp("taskwait")
                with omp("critical"):
                    out.append(1)
        """,
    )
    out = []
    f(out)
    assert out == [1, 1, 1]


def test_taskwait_outside_a_parallel_region_returns_when_the_task_has_run():
    """Outside a parallel region the task has already run when taskwait is reached, so the order is kept."""
    f = omp_function(
        """
        def f(out):
            with omp("task"):
                out.append("task")
            omp("taskwait")
            out.append("after")
        """,
    )
    out = []
    f(out)
    assert out == ["task", "after"]


# ---- the thread that waits starts only descendants ---------------------------------------------------------------

HOLDING_A_LOCK = """
import threading


@omp
def pair(lock, failures):
    with omp("task"):                         # holds the lock while it waits for its own child
        lock.acquire()
        with omp("task"):
            pass
        $wait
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
def test_the_thread_that_waits_does_not_start_a_task_that_is_not_a_descendant(threads):
    """If the thread of the first task started the second one inside its `taskwait`, the second would wait for a lock
    that the first one, below it in the stack, holds, and the program would not go on."""
    f = omp_function(HOLDING_A_LOCK, threads=threads, wait='omp("taskwait")')
    assert f(6) == 0
