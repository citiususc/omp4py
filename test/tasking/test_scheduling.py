"""The scheduling of the tasks: many tasks, trees of tasks and teams of different size.

These tests do not look at which thread executes a task (the standard does not say), but at what has to hold in
every schedule: each task is executed exactly once, the results that `taskwait` promises are there, and the
program does not hang, whatever the number of tasks (a thread whose queue is full executes the new task itself)
and whatever the size of the team.
"""

import pytest

from test.helpers import omp_function

TEAM_SIZES = [2, 3, 4, 8]


@pytest.mark.parametrize("threads", TEAM_SIZES)
def test_more_tasks_than_a_queue_holds(threads):
    """One thread creates thousands of tasks: when its queue is full it executes the new tasks itself."""
    f = omp_function(
        """
        @omp
        def create(count):
            with omp("task"):
                with omp("critical"):
                    count[0] += 1


        def f(n):
            count = [0]
            with omp("parallel num_threads($threads)"):
                with omp("single"):
                    for _ in range(n):
                        create(count)
            return count[0]
        """,
        threads=threads,
    )
    assert f(5000) == 5000


@pytest.mark.parametrize("threads", TEAM_SIZES)
def test_a_deep_tree_of_tasks(threads):
    """About two thousand tasks, each one waiting for its two children."""
    f = omp_function(
        """
        @omp
        def leaves(depth):
            if depth == 0:
                return 1
            left = right = 0
            with omp("task"):
                left = leaves(depth - 1)
            with omp("task"):
                right = leaves(depth - 1)
            omp("taskwait")
            return left + right


        def f(depth):
            result = []
            with omp("parallel num_threads($threads)"):
                with omp("single"):
                    result.append(leaves(depth))
            return result[0]
        """,
        threads=threads,
    )
    assert f(10) == 2**10


@pytest.mark.parametrize("threads", TEAM_SIZES)
def test_a_chain_of_tasks_that_wait_for_the_next_one(threads):
    """Each task creates one task and waits for it: the stack of the waiting threads grows with the chain."""
    f = omp_function(
        """
        @omp
        def chain(n):
            if n == 0:
                return 0
            value = 0
            with omp("task"):
                value = chain(n - 1) + 1
            omp("taskwait")
            return value


        def f(n):
            result = []
            with omp("parallel num_threads($threads)"):
                with omp("single"):
                    result.append(chain(n))
            return result[0]
        """,
        threads=threads,
    )
    assert f(40) == 40


@pytest.mark.parametrize("threads", [2, 4])
def test_tasks_that_create_tasks_without_waiting(threads):
    """Nobody waits: the barrier at the end of the region has to run the tasks that the tasks create."""
    f = omp_function(
        """
        @omp
        def spread(depth, count):
            with omp("critical"):
                count[0] += 1
            if depth > 0:
                for _ in range(3):
                    with omp("task"):
                        spread(depth - 1, count)


        def f(depth):
            count = [0]
            with omp("parallel num_threads($threads)"):
                with omp("single"):
                    spread(depth, count)
            return count[0]
        """,
        threads=threads,
    )
    assert f(5) == (3**6 - 1) // 2


@pytest.mark.parametrize("threads", [2, 4])
def test_a_barrier_in_the_middle_finishes_the_tasks_created_so_far(threads):
    """Tasks, a barrier, more tasks: after each barrier every thread sees the tasks of the phase done."""
    f = omp_function(
        """
        @omp
        def create(done):
            with omp("task"):
                with omp("critical"):
                    done.append(1)


        def f(n):
            done = []
            seen = []
            with omp("parallel num_threads($threads)"):
                with omp("single nowait"):
                    for _ in range(n):
                        create(done)
                omp("barrier")
                first = len(done)
                omp("barrier")
                with omp("single nowait"):
                    for _ in range(n):
                        create(done)
                omp("barrier")
                with omp("critical"):
                    seen.append((first, len(done)))
            return seen
        """,
        threads=threads,
    )
    assert f(30) == [(30, 60)] * threads


@pytest.mark.parametrize("threads", [2, 4])
def test_the_tasks_of_a_worksharing_loop(threads):
    """The tasks that the iterations of a `for` create belong to the thread that runs the iteration."""
    f = omp_function(
        """
        @omp
        def create(done):
            with omp("task"):
                with omp("critical"):
                    done.append(1)


        def f(n):
            done = []
            with omp("parallel num_threads($threads)"):
                with omp("for"):
                    for _ in range(n):
                        create(done)
                omp("taskwait")
            return len(done)
        """,
        threads=threads,
    )
    assert f(100) == 100


@pytest.mark.parametrize("threads", [2, 4])
def test_the_threads_of_a_team_can_run_each_a_tree_of_tasks_inside_a_task(threads):
    """A task that creates tasks inside a task: the waiting is nested two levels deep."""
    f = omp_function(
        """
        @omp
        def leaves(depth):
            if depth == 0:
                return 1
            left = right = 0
            with omp("task"):
                left = leaves(depth - 1)
            with omp("task"):
                right = leaves(depth - 1)
            omp("taskwait")
            return left + right


        def f(results):
            with omp("parallel num_threads($threads)"):
                with omp("single"):
                    with omp("task"):
                        value = leaves(7)
                        with omp("critical"):
                            results.append(value)
                    omp("taskwait")
        """,
        threads=threads,
    )
    results = []
    f(results)
    assert results == [2**7]
