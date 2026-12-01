"""The lock routines of the standard (OpenMP 4.5, section 3.3).

A lock is a variable that the program initializes before it uses it (`omp_init_lock`, `omp_init_nest_lock`). A simple
lock is set by one thread at a time. A nestable lock can be set again by the thread that owns it, and it counts the
times: it is available to the other threads when it has been unset as many times as it was set.

In C the routines get the address of the lock variable. In Python the variable is an object, `omp_lock_t` or
`omp_nest_lock_t`, that the routines get as the argument.

The owner of a lock is a **task**, not a thread: the implicit task of each thread in a parallel region (and the initial
task) and the explicit tasks. The worksharing constructs and `critical`, `master`... are part of the task that
contains them. A program that unsets a lock that its task does not own, or sets a simple lock that it already owns,
is not conforming; the routines raise `RuntimeError` for it.
"""

import threading

import pytest

from omp4py import (
    omp_destroy_lock,
    omp_destroy_nest_lock,
    omp_init_lock,
    omp_init_lock_with_hint,
    omp_init_nest_lock,
    omp_init_nest_lock_with_hint,
    omp_lock_hint_contended,
    omp_lock_hint_none,
    omp_lock_hint_nonspeculative,
    omp_lock_hint_speculative,
    omp_lock_hint_uncontended,
    omp_lock_t,
    omp_nest_lock_t,
    omp_set_lock,
    omp_set_nest_lock,
    omp_test_lock,
    omp_test_nest_lock,
    omp_unset_lock,
    omp_unset_nest_lock,
)
from test.helpers import omp_function

TIMEOUT = 30
HINTS = [omp_lock_hint_none, omp_lock_hint_uncontended, omp_lock_hint_contended, omp_lock_hint_nonspeculative, omp_lock_hint_speculative]


def in_another_thread(function):
    """Run `function` in a new thread and return what it returns."""
    result = []
    thread = threading.Thread(target=lambda: result.append(function()))
    thread.start()
    thread.join(TIMEOUT)
    assert not thread.is_alive()
    return result[0]


def simple():
    lock = omp_lock_t()
    omp_init_lock(lock)
    return lock


def nestable():
    lock = omp_nest_lock_t()
    omp_init_nest_lock(lock)
    return lock


# ---- simple locks ------------------------------------------------------------------------------------------------


def test_a_lock_is_set_and_unset():
    """A simple lock can be set and unset repeatedly by the same task."""
    lock = simple()
    omp_set_lock(lock)
    omp_unset_lock(lock)
    omp_set_lock(lock)
    omp_unset_lock(lock)


def test_omp_test_lock_sets_a_lock_that_is_available():
    """omp_test_lock returns true and leaves the lock set when it was available."""
    lock = simple()
    assert omp_test_lock(lock) is True
    omp_unset_lock(lock)


def test_omp_test_lock_does_not_wait_for_a_lock_that_is_set():
    """omp_test_lock returns false at once if another task holds the lock, and true after it is unset."""
    lock = simple()
    omp_set_lock(lock)
    assert in_another_thread(lambda: omp_test_lock(lock)) is False
    omp_unset_lock(lock)
    assert in_another_thread(lambda: omp_test_lock(lock)) is True


def test_omp_set_lock_waits_until_the_lock_is_unset():
    """omp_set_lock blocks while another task holds the lock and proceeds once it is unset."""
    lock = simple()
    omp_set_lock(lock)
    waiting, got_it = threading.Event(), threading.Event()

    def other():
        waiting.set()
        omp_set_lock(lock)
        got_it.set()
        omp_unset_lock(lock)

    thread = threading.Thread(target=other)
    thread.start()
    assert waiting.wait(TIMEOUT)
    omp_unset_lock(lock)
    assert got_it.wait(TIMEOUT)
    thread.join(TIMEOUT)


def test_a_lock_gives_mutual_exclusion():
    """A read-modify-write on a shared counter under a simple lock loses no updates."""
    lock = simple()
    counter = [0]

    def work():
        for _ in range(3000):
            omp_set_lock(lock)
            value = counter[0]
            threading.Event().wait(0)  # let the other threads in, if the lock does not stop them
            counter[0] = value + 1
            omp_unset_lock(lock)

    threads = [threading.Thread(target=work) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(TIMEOUT)
    assert counter[0] == 6 * 3000


def test_the_locks_are_independent():
    """Holding one lock does not affect the availability of another lock."""
    first, second = simple(), simple()
    omp_set_lock(first)
    assert omp_test_lock(second) is True
    omp_unset_lock(second)
    omp_unset_lock(first)


def test_a_lock_can_be_destroyed_and_initialized_again():
    """After omp_destroy_lock the same variable can be initialized and used again."""
    lock = simple()
    omp_destroy_lock(lock)
    omp_init_lock(lock)
    omp_set_lock(lock)
    omp_unset_lock(lock)
    omp_destroy_lock(lock)


@pytest.mark.parametrize("hint", [*HINTS, HINTS[1] | HINTS[3], 64])
def test_a_lock_that_is_initialized_with_a_hint_is_a_lock(hint):
    """Any hint, even an unknown one, is only advice: the lock still gives exclusion between tasks."""
    lock = omp_lock_t()
    omp_init_lock_with_hint(lock, hint)
    assert omp_test_lock(lock) is True
    assert in_another_thread(lambda: omp_test_lock(lock)) is False
    omp_unset_lock(lock)
    omp_destroy_lock(lock)


def test_the_hints_that_the_standard_defines():
    """The omp_lock_hint_* constants have the values 0, 1, 2, 4 and 8 of the standard."""
    assert HINTS == [0, 1, 2, 4, 8]


@pytest.mark.parametrize("routine", [omp_set_lock, omp_unset_lock, omp_test_lock])
def test_a_lock_that_is_not_initialized_cannot_be_used(routine):
    """Using a lock that was never initialized raises RuntimeError instead of misbehaving."""
    with pytest.raises(RuntimeError):
        routine(omp_lock_t())


def test_a_lock_that_was_destroyed_cannot_be_used():
    """Using a lock after omp_destroy_lock and before a new init raises RuntimeError."""
    lock = simple()
    omp_destroy_lock(lock)
    with pytest.raises(RuntimeError):
        omp_set_lock(lock)


def test_a_lock_that_is_not_set_cannot_be_unset():
    """Unsetting a lock that is not set is not conforming and raises RuntimeError."""
    lock = simple()
    with pytest.raises(RuntimeError):
        omp_unset_lock(lock)


def test_a_lock_protects_a_block_of_the_parallel_region():
    """A simple lock shared by the threads of a parallel region makes a counter update atomic."""
    f = omp_function(
        """
        def f(counter):
            lock = omp_lock_t()
            omp_init_lock(lock)
            with omp("parallel num_threads(4)"):
                for _ in range(2000):
                    omp_set_lock(lock)
                    value = counter[0]
                    counter[0] = value + 1
                    omp_unset_lock(lock)
            omp_destroy_lock(lock)
        """,
    )
    counter = [0]
    f(counter)
    assert counter[0] == 4 * 2000


# ---- nestable locks ----------------------------------------------------------------------------------------------


def test_omp_test_nest_lock_returns_the_nesting_count():
    """omp_test_nest_lock returns the new nesting count, and counts mix with omp_set_nest_lock."""
    lock = nestable()
    assert [omp_test_nest_lock(lock), omp_test_nest_lock(lock), omp_test_nest_lock(lock)] == [1, 2, 3]
    omp_set_nest_lock(lock)
    assert omp_test_nest_lock(lock) == 5
    for _ in range(5):
        omp_unset_nest_lock(lock)


def test_a_thread_that_owns_a_nestable_lock_can_set_it_again():
    """The owner of a nestable lock can set it again without blocking, and unsets it as often."""
    lock = nestable()
    omp_set_nest_lock(lock)
    omp_set_nest_lock(lock)
    omp_unset_nest_lock(lock)
    omp_unset_nest_lock(lock)


def test_the_other_threads_cannot_set_a_nestable_lock_until_it_is_unset_as_many_times_as_it_was_set():
    """A nestable lock stays unavailable to other tasks until its count returns to zero."""
    lock = nestable()
    omp_set_nest_lock(lock)
    omp_set_nest_lock(lock)
    assert in_another_thread(lambda: omp_test_nest_lock(lock)) == 0
    omp_unset_nest_lock(lock)
    assert in_another_thread(lambda: omp_test_nest_lock(lock)) == 0  # the count is 1 yet
    omp_unset_nest_lock(lock)

    def take_it():
        count = omp_test_nest_lock(lock)
        omp_unset_nest_lock(lock)
        return count

    assert in_another_thread(take_it) == 1


def test_omp_set_nest_lock_waits_until_the_lock_is_unset():
    """omp_set_nest_lock blocks while another task owns the lock and proceeds once it is released."""
    lock = nestable()
    omp_set_nest_lock(lock)
    waiting, got_it = threading.Event(), threading.Event()

    def other():
        waiting.set()
        omp_set_nest_lock(lock)
        got_it.set()
        omp_unset_nest_lock(lock)

    thread = threading.Thread(target=other)
    thread.start()
    assert waiting.wait(TIMEOUT)
    omp_unset_nest_lock(lock)
    assert got_it.wait(TIMEOUT)
    thread.join(TIMEOUT)


def test_a_nestable_lock_gives_mutual_exclusion():
    """A counter update under a doubly set nestable lock loses no updates between threads."""
    lock = nestable()
    counter = [0]

    def work():
        for _ in range(2500):
            omp_set_nest_lock(lock)
            omp_set_nest_lock(lock)
            value = counter[0]
            threading.Event().wait(0)
            counter[0] = value + 1
            omp_unset_nest_lock(lock)
            omp_unset_nest_lock(lock)

    threads = [threading.Thread(target=work) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(TIMEOUT)
    assert counter[0] == 6 * 2500


def test_a_thread_that_does_not_own_a_nestable_lock_cannot_unset_it():
    """Unsetting a nestable lock owned by another task raises RuntimeError and the owner keeps it."""
    lock = nestable()
    omp_set_nest_lock(lock)

    def unset():
        try:
            omp_unset_nest_lock(lock)
        except RuntimeError:
            return "error"
        return "unset"

    assert in_another_thread(unset) == "error"
    assert omp_test_nest_lock(lock) == 2  # it is still owned by this thread
    omp_unset_nest_lock(lock)
    omp_unset_nest_lock(lock)


def test_a_nestable_lock_that_is_not_set_cannot_be_unset():
    """Unsetting a nestable lock whose count is zero is not conforming and raises RuntimeError."""
    with pytest.raises(RuntimeError):
        omp_unset_nest_lock(nestable())


@pytest.mark.parametrize("routine", [omp_set_nest_lock, omp_unset_nest_lock, omp_test_nest_lock])
def test_a_nestable_lock_that_is_not_initialized_cannot_be_used(routine):
    """Using a nestable lock that was never initialized raises RuntimeError."""
    with pytest.raises(RuntimeError):
        routine(omp_nest_lock_t())


def test_a_nestable_lock_can_be_destroyed_and_initialized_again():
    """A destroyed nestable lock is unusable until re-initialized, and then its count starts from zero."""
    lock = nestable()
    omp_destroy_nest_lock(lock)
    with pytest.raises(RuntimeError):
        omp_set_nest_lock(lock)
    omp_init_nest_lock(lock)
    assert omp_test_nest_lock(lock) == 1  # the count starts at zero again
    omp_unset_nest_lock(lock)
    omp_destroy_nest_lock(lock)


@pytest.mark.parametrize("hint", [*HINTS, 64])
def test_a_nestable_lock_that_is_initialized_with_a_hint_is_a_nestable_lock(hint):
    """Any hint, even an unknown one, still gives a nestable lock that counts and excludes other tasks."""
    lock = omp_nest_lock_t()
    omp_init_nest_lock_with_hint(lock, hint)
    assert [omp_test_nest_lock(lock), omp_test_nest_lock(lock)] == [1, 2]
    assert in_another_thread(lambda: omp_test_nest_lock(lock)) == 0
    omp_unset_nest_lock(lock)
    omp_unset_nest_lock(lock)
    omp_destroy_nest_lock(lock)


def test_a_nestable_lock_is_used_by_a_recursive_function_in_the_parallel_region():
    """A nestable lock lets a recursive function re-set it inside a region, and updates are not lost."""
    f = omp_function(
        """
        def f(counter):
            lock = omp_nest_lock_t()
            omp_init_nest_lock(lock)

            def visit(depth):
                omp_set_nest_lock(lock)
                value = counter[0]
                counter[0] = value + 1
                if depth:
                    visit(depth - 1)
                omp_unset_nest_lock(lock)

            with omp("parallel num_threads(4)"):
                for _ in range(300):
                    visit(3)
            omp_destroy_nest_lock(lock)
        """,
    )
    counter = [0]
    f(counter)
    assert counter[0] == 4 * 300 * 4


# ---- the owner of a lock is a task -------------------------------------------------------------------------------


def test_a_simple_lock_that_one_thread_sets_cannot_be_unset_by_another():
    """Another task that unsets a held simple lock gets RuntimeError and the lock stays set."""
    lock = simple()
    omp_set_lock(lock)

    def unset():
        try:
            omp_unset_lock(lock)
        except RuntimeError:
            return "error"
        return "unset"

    assert in_another_thread(unset) == "error"
    assert in_another_thread(lambda: omp_test_lock(lock)) is False  # it is still set
    omp_unset_lock(lock)
    assert in_another_thread(lambda: omp_test_lock(lock)) is True  # now it is available


def test_many_threads_that_unset_a_lock_that_they_do_not_own_all_get_an_error():
    """Concurrent non-owners unsetting a held lock all fail and none of them releases it."""
    lock = simple()
    omp_set_lock(lock)
    start = threading.Barrier(8, timeout=TIMEOUT)
    results = []

    def unset():
        start.wait()
        try:
            omp_unset_lock(lock)
            results.append("unset")
        except RuntimeError:
            results.append("error")

    threads = [threading.Thread(target=unset) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(TIMEOUT)
    assert results == ["error"] * 8
    assert in_another_thread(lambda: omp_test_lock(lock)) is False  # still owned by this task
    omp_unset_lock(lock)


def test_a_task_that_sets_a_simple_lock_that_it_owns_gets_an_error_and_does_not_wait_for_ever():
    """Setting a simple lock twice would deadlock, so the second set raises RuntimeError instead."""
    lock = simple()
    omp_set_lock(lock)
    with pytest.raises(RuntimeError):
        omp_set_lock(lock)
    omp_unset_lock(lock)


def test_omp_test_lock_is_false_for_the_task_that_owns_the_lock():
    """A simple lock is not reentrant: omp_test_lock returns false even for the task that owns it."""
    lock = simple()
    omp_set_lock(lock)
    assert omp_test_lock(lock) is False
    omp_unset_lock(lock)


def test_a_nestable_lock_that_one_thread_sets_cannot_be_unset_by_another_and_keeps_its_count():
    """A failed unset by a non-owner does not change the nesting count of the nestable lock."""
    lock = nestable()
    omp_set_nest_lock(lock)
    omp_set_nest_lock(lock)

    def unset():
        try:
            omp_unset_nest_lock(lock)
        except RuntimeError:
            return "error"
        return "unset"

    assert in_another_thread(unset) == "error"
    assert omp_test_nest_lock(lock) == 3  # the count was 2
    for _ in range(3):
        omp_unset_nest_lock(lock)
    assert in_another_thread(lambda: omp_test_nest_lock(lock)) == 1


def test_the_implicit_task_of_a_region_is_not_the_task_that_set_the_simple_lock():
    """A region's implicit task is a new owner, even on the same thread: it cannot test or unset the lock."""
    f = omp_function(
        """
        def f(lock, out):
            omp_set_lock(lock)
            with omp("parallel num_threads(1)"):  # the thread is the same, the task is not
                out.append(omp_test_lock(lock))
                try:
                    omp_unset_lock(lock)
                    out.append("unset")
                except RuntimeError:
                    out.append("error")
            omp_unset_lock(lock)  # the task of before the region owns the lock again
            out.append("unset after the region")
        """,
    )
    lock, out = simple(), []
    f(lock, out)
    assert out == [False, "error", "unset after the region"]


def test_the_implicit_task_of_a_region_is_not_the_task_that_set_the_nestable_lock():
    """A nestable lock owned outside a region is not available to the implicit task of the region."""
    f = omp_function(
        """
        def f(lock, out):
            omp_set_nest_lock(lock)
            with omp("parallel num_threads(1)"):
                out.append(omp_test_nest_lock(lock))  # 0: it is owned by another task
            out.append(omp_test_nest_lock(lock))  # 2: the task of before the region is the owner
            omp_unset_nest_lock(lock)
            omp_unset_nest_lock(lock)
        """,
    )
    lock, out = nestable(), []
    f(lock, out)
    assert out == [0, 2]


@pytest.mark.parametrize("construct", ["for", "sections", "single", "critical", "master"])
def test_the_constructs_that_are_not_tasks_own_the_locks_of_the_task_that_contains_them(construct):
    """Worksharing, critical and master are part of their task, so they re-enter its nestable lock."""
    body = {
        "for": 'with omp("for"):\n                    for i in range(1):\n                        out.append(omp_test_nest_lock(lock))',
        "sections": 'with omp("sections"):\n                    with omp("section"):\n                        out.append(omp_test_nest_lock(lock))',
        "single": 'with omp("single"):\n                    out.append(omp_test_nest_lock(lock))',
        "critical": 'with omp("critical"):\n                    out.append(omp_test_nest_lock(lock))',
        "master": 'with omp("master"):\n                    out.append(omp_test_nest_lock(lock))',
    }[construct]
    f = omp_function(
        f"""
        def f(lock, out):
            with omp("parallel num_threads(1)"):
                omp_set_nest_lock(lock)
                {body}
                omp_unset_nest_lock(lock)
        """,
    )
    lock, out = nestable(), []
    f(lock, out)
    assert out == [2]  # the construct re-entered the lock of its task: it did not have to wait


def test_the_threads_of_a_team_are_different_owners_of_a_simple_lock():
    """Each thread of a team owns its own lock, so unsetting a teammate's lock raises RuntimeError."""
    f = omp_function(
        """
        def f(locks, out):
            with omp("parallel num_threads(3)"):
                me = omp_get_thread_num()
                omp_set_lock(locks[me])
                omp("barrier")
                other = locks[(me + 1) % 3]
                try:
                    omp_unset_lock(other)  # set by the task of another thread
                    out.append("unset")
                except RuntimeError:
                    out.append("error")
                omp("barrier")
                omp_unset_lock(locks[me])
        """,
    )
    locks, out = [simple() for _ in range(3)], []
    f(locks, out)
    assert out == ["error"] * 3


def test_the_threads_of_a_team_use_their_own_locks_in_a_for_and_a_single():
    """Inside for and single, a thread re-enters the lock it set earlier and sees count 2."""
    f = omp_function(
        """
        def f(locks, out):
            with omp("parallel num_threads(3)"):
                me = omp_get_thread_num()
                omp_set_nest_lock(locks[me])
                with omp("for"):
                    for i in range(3):
                        out.append(("for", omp_test_nest_lock(locks[me])))
                        omp_unset_nest_lock(locks[me])
                with omp("single"):
                    out.append(("single", omp_test_nest_lock(locks[me])))
                    omp_unset_nest_lock(locks[me])
                omp_unset_nest_lock(locks[me])
        """,
    )
    locks, out = [nestable() for _ in range(3)], []
    f(locks, out)
    assert sorted(count for kind, count in out if kind == "for") == [2, 2, 2]
    assert [count for kind, count in out if kind == "single"] == [2]


def test_a_lock_is_not_corrupted_by_threads_that_unset_it_while_the_owners_use_it():
    """Failed unsets by non-owners never release a held lock, so owners keep mutual exclusion."""
    lock = simple()
    counter, errors = [0], []
    stop = threading.Event()

    def worker():
        for _ in range(2000):
            omp_set_lock(lock)
            value = counter[0]
            counter[0] = value + 1
            omp_unset_lock(lock)

    def intruder():
        while not stop.is_set():
            try:
                omp_unset_lock(lock)
                errors.append("an intruder unset a lock that it does not own")
            except RuntimeError:
                pass

    workers = [threading.Thread(target=worker) for _ in range(4)]
    intruders = [threading.Thread(target=intruder) for _ in range(3)]
    for thread in workers + intruders:
        thread.start()
    for thread in workers:
        thread.join(TIMEOUT)
    stop.set()
    for thread in intruders:
        thread.join(TIMEOUT)
    assert errors == []
    assert counter[0] == 4 * 2000
