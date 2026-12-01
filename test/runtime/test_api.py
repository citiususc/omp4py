"""The runtime library routines of the standard that omp4py implements: the ones that query and set the internal
control variables (ICVs) of the thread team, the nesting levels and the loop schedule, and the ones that tell the
number of processors, the teams, the tasks and the places (thread affinity).

Most ICVs belong to the task that sets them: a thread that calls `omp_set_num_threads` changes what its own
parallel regions use, not what the other threads or the code that started the region see.
"""

import array
import os
import threading
import warnings

import pytest

from omp4py import (
    omp_get_active_level,
    omp_get_ancestor_thread_num,
    omp_get_dynamic,
    omp_get_level,
    omp_get_max_active_levels,
    omp_get_max_task_priority,
    omp_get_max_threads,
    omp_get_nested,
    omp_get_num_places,
    omp_get_num_procs,
    omp_get_num_teams,
    omp_get_num_threads,
    omp_get_partition_num_places,
    omp_get_partition_place_nums,
    omp_get_place_num,
    omp_get_place_num_procs,
    omp_get_place_proc_ids,
    omp_get_proc_bind,
    omp_get_schedule,
    omp_get_team_num,
    omp_get_team_size,
    omp_get_thread_limit,
    omp_get_thread_num,
    omp_in_final,
    omp_in_parallel,
    omp_proc_bind_close,
    omp_proc_bind_false,
    omp_proc_bind_master,
    omp_proc_bind_spread,
    omp_proc_bind_true,
    omp_sched_auto,
    omp_sched_dynamic,
    omp_sched_guided,
    omp_sched_monotonic,
    omp_sched_static,
    omp_set_dynamic,
    omp_set_max_active_levels,
    omp_set_nested,
    omp_set_num_threads,
    omp_set_schedule,
)
from test.helpers import omp_function


@pytest.fixture(autouse=True)
def restore_icvs():
    """Leave the ICVs of the calling thread and the device as they were."""
    threads, dynamic, levels, schedule = omp_get_max_threads(), omp_get_dynamic(), omp_get_max_active_levels(), omp_get_schedule()
    yield
    omp_set_num_threads(threads)
    omp_set_dynamic(dynamic)
    omp_set_max_active_levels(levels)
    omp_set_schedule(*schedule)


# ---- the team ----------------------------------------------------------------------------------------------------


def test_omp_set_num_threads_is_what_omp_get_max_threads_returns():
    """The value set by omp_set_num_threads is the nthreads-var that omp_get_max_threads reports."""
    omp_set_num_threads(5)
    assert omp_get_max_threads() == 5


@pytest.mark.parametrize("value", [0, -1, -100])
def test_a_number_of_threads_below_one_is_not_valid_and_is_ignored(value):
    """A value below one leaves nthreads-var unchanged, so the next region still uses the previous number."""
    omp_set_num_threads(3)
    omp_set_num_threads(value)
    assert omp_get_max_threads() == 3
    f = omp_function(
        """
        def f(out):
            with omp("parallel"):
                out.append(omp_get_num_threads())
        """,
    )
    out = []
    f(out)
    assert out == [3] * 3


def test_outside_of_a_region():
    """Code outside any region is the initial thread: thread 0 of a team of 1, not in a parallel region."""
    assert (omp_get_thread_num(), omp_get_num_threads(), omp_in_parallel()) == (0, 1, False)


def test_omp_get_max_threads_inside_a_region_is_the_icv_not_the_team_size():
    """Inside a region omp_get_max_threads still reports nthreads-var, not the size of the team."""
    omp_set_num_threads(4)
    f = omp_function(
        """
        def f(out):
            with omp("parallel num_threads(2)"):
                out.append((omp_get_num_threads(), omp_get_max_threads()))
        """,
    )
    out = []
    f(out)
    assert out == [(2, 4)] * 2


def test_the_thread_that_calls_omp_set_num_threads_is_the_only_one_that_changes():
    """The new value is the one of the thread that set it, so the code after the region does not see it."""
    omp_set_num_threads(2)
    f = omp_function(
        """
        def f(out):
            with omp("parallel num_threads(3)"):
                if omp_get_thread_num() == 1:
                    omp_set_num_threads(7)
                omp("barrier")
                out.append((omp_get_thread_num(), omp_get_max_threads()))
        """,
    )
    out = []
    f(out)
    assert sorted(out) == [(0, 2), (1, 7), (2, 2)]
    assert omp_get_max_threads() == 2


def test_a_thread_that_is_not_in_the_team_starts_with_the_initial_value_of_the_icvs():
    """A thread outside the team does not inherit nthreads-var: it starts from the initial value."""
    omp_set_num_threads(6)
    seen = []
    thread = threading.Thread(target=lambda: seen.append(omp_get_max_threads()))
    thread.start()
    thread.join()
    assert seen != [6]


def test_dynamic_adjustment_can_be_set_and_asked():
    """omp_get_dynamic returns the dyn-var value that omp_set_dynamic stored, true and false."""
    omp_set_dynamic(True)
    assert omp_get_dynamic() is True
    omp_set_dynamic(False)
    assert omp_get_dynamic() is False


def test_dynamic_adjustment_belongs_to_the_task():
    """dyn-var is per task: setting it in another thread does not change the value seen by this one."""
    omp_set_dynamic(False)
    seen = []
    thread = threading.Thread(target=lambda: (omp_set_dynamic(True), seen.append(omp_get_dynamic())))
    thread.start()
    thread.join()
    assert seen == [True]
    assert omp_get_dynamic() is False


def test_the_thread_limit_is_a_positive_number():
    """thread-limit-var is at least one, since the initial thread itself counts toward the limit."""
    assert omp_get_thread_limit() >= 1


# ---- nesting -----------------------------------------------------------------------------------------------------


def test_the_nesting_limit_can_be_set_and_asked():
    """omp_get_max_active_levels returns the max-active-levels-var that omp_set_max_active_levels stored."""
    omp_set_max_active_levels(3)
    assert omp_get_max_active_levels() == 3


def test_a_negative_nesting_limit_is_ignored():
    """A negative value is not valid for omp_set_max_active_levels, so the limit is left as it was."""
    omp_set_max_active_levels(2)
    omp_set_max_active_levels(-1)
    assert omp_get_max_active_levels() == 2


def test_the_deprecated_nested_routines_follow_the_nesting_limit():
    """omp_set_nested(True) allows more than one active level and False restricts it to one."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        omp_set_nested(True)
        assert omp_get_nested() is True
        assert omp_get_max_active_levels() > 1
        omp_set_nested(False)
        assert omp_get_nested() is False
        assert omp_get_max_active_levels() == 1


NESTED = """
def f(out):
    with omp("parallel num_threads(3)"):
        outer = omp_get_thread_num()
        with omp("parallel num_threads(2)"):
            out.append((outer, omp_get_thread_num(), omp_get_num_threads(), omp_get_level(), omp_get_active_level()))
"""


def test_nested_regions_are_active_when_the_limit_allows_it():
    """With max-active-levels 2 the inner regions get their own team of 2 and count as active levels."""
    omp_set_max_active_levels(2)
    out = []
    omp_function(NESTED)(out)
    assert sorted(out) == sorted((o, i, 2, 2, 2) for o in range(3) for i in range(2))


def test_nested_regions_have_one_thread_when_the_limit_is_reached():
    """With max-active-levels 1 the inner regions are serialized: one thread, a level but not active."""
    omp_set_max_active_levels(1)
    out = []
    omp_function(NESTED)(out)
    assert sorted(out) == [(o, 0, 1, 2, 1) for o in range(3)]


@pytest.mark.parametrize("limit", [1, 2, 3])
def test_the_limit_counts_only_the_active_regions(limit):
    """A region that executes with one thread (`if(false)`) does not use one of the allowed levels."""
    omp_set_max_active_levels(limit)
    f = omp_function(
        """
        def f(out):
            with omp("parallel if(False)"):
                with omp("parallel num_threads(2)"):
                    out.append((omp_get_level(), omp_get_active_level(), omp_get_num_threads()))
        """,
    )
    out = []
    f(out)
    assert sorted(out) == [(2, 1, 2)] * 2


def test_levels_and_active_levels_outside_a_region():
    """Outside any region both the nesting level and the active level are zero."""
    assert (omp_get_level(), omp_get_active_level()) == (0, 0)


def test_a_region_with_one_thread_is_a_level_but_not_an_active_level():
    """A region with a team of 1 raises omp_get_level but not omp_get_active_level, and is not in_parallel."""
    f = omp_function(
        """
        def f(out):
            with omp("parallel num_threads(1)"):
                out.append((omp_get_level(), omp_get_active_level(), omp_in_parallel()))
        """,
    )
    out = []
    f(out)
    assert out == [(1, 0, False)]


def test_omp_get_ancestor_thread_num_and_omp_get_team_size():
    """For each level up to the current one the routines give the ancestor thread number and team size."""
    omp_set_max_active_levels(2)
    f = omp_function(
        """
        def f(out):
            with omp("parallel num_threads(3)"):
                outer = omp_get_thread_num()
                with omp("parallel num_threads(2)"):
                    inner = omp_get_thread_num()
                    out.append((
                        outer,
                        inner,
                        [omp_get_ancestor_thread_num(level) for level in (0, 1, 2)],
                        [omp_get_team_size(level) for level in (0, 1, 2)],
                    ))
        """,
    )
    out = []
    f(out)
    assert sorted(out) == sorted((o, i, [0, o, i], [1, 3, 2]) for o in range(3) for i in range(2))


@pytest.mark.parametrize("level", [-1, 1, 2])
def test_levels_that_do_not_exist(level):
    """A level that is negative or deeper than the current one gives -1 for the thread and the team size."""
    assert omp_get_ancestor_thread_num(level) == -1
    assert omp_get_team_size(level) == -1


def test_level_zero_is_the_initial_thread():
    """Level 0 is always the initial thread: its thread number is 0 and its team size is 1."""
    assert omp_get_ancestor_thread_num(0) == 0
    assert omp_get_team_size(0) == 1


# ---- schedule ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", [omp_sched_static, omp_sched_dynamic, omp_sched_guided])
@pytest.mark.parametrize("chunk", [1, 4, 100])
def test_omp_get_schedule_returns_what_omp_set_schedule_sets(kind, chunk):
    """omp_get_schedule gives back the kind and chunk size that omp_set_schedule stored in run-sched-var."""
    omp_set_schedule(kind, chunk)
    assert omp_get_schedule() == (kind, chunk)


def test_the_monotonic_modifier_is_kept():
    """The monotonic modifier OR-ed into the kind is stored and returned by omp_get_schedule, not stripped."""
    omp_set_schedule(omp_sched_dynamic | omp_sched_monotonic, 3)
    assert omp_get_schedule() == (omp_sched_dynamic | omp_sched_monotonic, 3)


def test_the_auto_schedule_can_be_set():
    """The auto kind is accepted with chunk 0, with and without the monotonic modifier."""
    omp_set_schedule(omp_sched_dynamic, 2)
    omp_set_schedule(omp_sched_auto, 0)
    assert omp_get_schedule()[0] == omp_sched_auto
    omp_set_schedule(omp_sched_auto | omp_sched_monotonic, 0)
    assert omp_get_schedule()[0] == omp_sched_auto | omp_sched_monotonic


@pytest.mark.parametrize("kind", [0, 5, 6, 7, 99, -1, 1 << 40])
def test_a_value_that_is_not_a_schedule_kind_is_ignored(kind):
    """An unknown kind, plain or with the monotonic modifier, leaves run-sched-var unchanged."""
    omp_set_schedule(omp_sched_guided, 6)
    omp_set_schedule(kind, 3)
    omp_set_schedule(kind | omp_sched_monotonic, 3)
    assert omp_get_schedule() == (omp_sched_guided, 6)


@pytest.mark.parametrize("kind", [omp_sched_static, omp_sched_dynamic, omp_sched_guided])
@pytest.mark.parametrize("chunk", [0, -1, -50])
def test_a_chunk_size_below_one_selects_the_default(kind, chunk):
    """A chunk size below one resets to the implementation default, which omp_get_schedule reports as -1."""
    omp_set_schedule(kind, 5)
    omp_set_schedule(kind, chunk)
    assert omp_get_schedule() == (kind, -1)


def test_the_schedule_belongs_to_the_task():
    """A thread that sets the schedule does not change the one of the other threads."""
    omp_set_schedule(omp_sched_static, 2)
    seen = []

    def other():
        before = omp_get_schedule()
        omp_set_schedule(omp_sched_dynamic, 9)
        seen.append((before, omp_get_schedule()))

    thread = threading.Thread(target=other)
    thread.start()
    thread.join()
    assert omp_get_schedule() == (omp_sched_static, 2)
    assert seen[0][0] != (omp_sched_static, 2)
    assert seen[0][1] == (omp_sched_dynamic, 9)


def test_the_schedule_set_by_one_thread_of_a_team_is_not_seen_by_the_others():
    """run-sched-var is per task, so the other threads of the team keep the schedule they had."""
    omp_set_schedule(omp_sched_static, 2)
    f = omp_function(
        """
        def f(out):
            with omp("parallel num_threads(3)"):
                if omp_get_thread_num() == 1:
                    omp_set_schedule(omp_sched_dynamic, 5)
                omp("barrier")
                out.append((omp_get_thread_num(), omp_get_schedule()))
        """,
    )
    out = []
    f(out)
    assert sorted(out) == [(0, (omp_sched_static, 2)), (1, (omp_sched_dynamic, 5)), (2, (omp_sched_static, 2))]


# ---- processors --------------------------------------------------------------------------------------------------


def test_omp_get_num_procs_is_the_number_of_processors_that_the_process_can_use():
    """The number of processors is the count of CPUs available to the process, and at least one."""
    assert omp_get_num_procs() >= 1
    assert omp_get_num_procs() == (os.process_cpu_count() or 1)


def test_omp_get_num_procs_is_the_same_inside_a_region():
    """omp_get_num_procs does not depend on the team: every thread of a region sees the same device value."""
    f = omp_function(
        """
        def f(out):
            with omp("parallel num_threads(3)"):
                out.append(omp_get_num_procs())
        """,
    )
    out = []
    f(out)
    assert out == [omp_get_num_procs()] * 3


# ---- teams -------------------------------------------------------------------------------------------------------


def test_outside_of_a_teams_region_there_is_one_team_and_it_is_the_number_zero():
    """Without a teams construct the program is a league of one team, numbered 0."""
    assert (omp_get_num_teams(), omp_get_team_num()) == (1, 0)


def test_a_parallel_region_is_not_a_teams_region():
    """A parallel region does not create teams of a league: there is still one team, the number 0."""
    f = omp_function(
        """
        def f(out):
            with omp("parallel num_threads(4)"):
                out.append((omp_get_num_teams(), omp_get_team_num()))
        """,
    )
    out = []
    f(out)
    assert out == [(1, 0)] * 4


# ---- tasks -------------------------------------------------------------------------------------------------------


def test_omp_in_final_is_false_when_there_is_no_final_task():
    """omp_in_final is false in the initial task and in implicit tasks when no final clause is involved."""
    f = omp_function(
        """
        def f(out):
            out.append(omp_in_final())
            with omp("parallel num_threads(3)"):
                out.append(omp_in_final())
        """,
    )
    out = []
    f(out)
    assert out == [False] * 4


def test_the_maximum_priority_of_the_tasks_is_not_negative():
    """max-task-priority-var is zero or more; zero means that task priorities are not supported."""
    assert omp_get_max_task_priority() >= 0


# ---- thread affinity ---------------------------------------------------------------------------------------------


def test_the_affinity_policies_that_the_standard_defines():
    """The omp_proc_bind_* constants have the values 0 to 4 that omp_get_proc_bind uses."""
    policies = (omp_proc_bind_false, omp_proc_bind_true, omp_proc_bind_master, omp_proc_bind_close, omp_proc_bind_spread)
    assert policies == (0, 1, 2, 3, 4)


def test_the_policy_is_one_of_the_standard():
    """omp_get_proc_bind returns one of the five policy constants defined by the standard."""
    assert omp_get_proc_bind() in (0, 1, 2, 3, 4)


def test_a_thread_that_is_not_bound_to_a_place_has_no_place_number():
    """An unbound thread, initial or in a region, gets -1 from omp_get_place_num."""
    f = omp_function(
        """
        def f(out):
            out.append(omp_get_place_num())
            with omp("parallel num_threads(3)"):
                out.append(omp_get_place_num())
        """,
    )
    out = []
    f(out)
    assert out == [-1] * 4


def test_the_places_that_do_not_exist_have_no_processors():
    """An out-of-range place has zero processors and omp_get_place_proc_ids leaves the array untouched."""
    places = omp_get_num_places()
    assert omp_get_place_num_procs(-1) == 0
    assert omp_get_place_num_procs(places) == 0
    assert omp_get_place_num_procs(places + 10) == 0
    ids = [-1, -1]
    omp_get_place_proc_ids(-1, ids)
    omp_get_place_proc_ids(places, ids)
    assert ids == [-1, -1]  # nothing is done for a place that does not exist


def test_the_processors_of_the_places():
    """Every existing place has at least one processor and omp_get_place_proc_ids fills in valid ids."""
    for place in range(omp_get_num_places()):
        count = omp_get_place_num_procs(place)
        assert count >= 1
        ids = [-1] * count
        omp_get_place_proc_ids(place, ids)
        assert all(proc >= 0 for proc in ids)


def test_the_place_ids_can_be_written_in_an_array():
    """omp_get_place_proc_ids accepts any writable integer buffer such as array.array, not just lists."""
    for place in range(omp_get_num_places()):
        ids = array.array("q", [-1] * omp_get_place_num_procs(place))
        omp_get_place_proc_ids(place, ids)
        assert all(proc >= 0 for proc in ids)


def test_the_partition_of_a_task_without_binding_is_the_whole_list_of_places():
    """Without binding, place-partition-var is the whole place list, in order from 0."""
    places = omp_get_num_places()
    assert omp_get_partition_num_places() == places
    numbers = [-1] * places
    omp_get_partition_place_nums(numbers)
    assert numbers == list(range(places))


def test_the_partition_is_the_same_in_a_parallel_region():
    """A region without proc_bind passes the whole partition on, so the threads see the full place list."""
    f = omp_function(
        """
        def f(out):
            with omp("parallel num_threads(2)"):
                numbers = [-1] * omp_get_partition_num_places()
                omp_get_partition_place_nums(numbers)
                out.append((omp_get_partition_num_places(), numbers))
        """,
    )
    out = []
    f(out)
    expected = (omp_get_num_places(), list(range(omp_get_num_places())))
    assert out == [expected] * 2
