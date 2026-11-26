# cython: boundscheck=False, wraparound=False, nonecheck=False, initializedcheck=False
"""Thread team routines of the OpenMP API for the `omp4py` runtime.

The routines query and control the thread team and the settings that govern the parallel regions that a task
encounters: the number of threads and processors, the dynamic adjustment of the team size, nesting, the schedule of
the `schedule(runtime)` loops and cancellation.

Most of these settings are internal control variables (ICVs) that belong to the *task* that sets them: a thread that
calls `omp_set_num_threads` changes what its own subsequent parallel regions use, not what the other threads of the
team do. The exceptions are the limit of nested active regions (`omp_set_max_active_levels` and the deprecated
`omp_set_nested`), which belongs to the device and is the same for all the tasks, and cancellation, which belongs
to the program and is only set with the `OMP_CANCELLATION` environment variable.
"""

from __future__ import annotations

import os
import typing
from warnings import deprecated

import cython

# BEGIN_CYTHON_IMPORTS
from omp4py.runtime.lowlevel.numeric import new_pyint_array, pyint, pyint_array
from omp4py.runtime.tasks.context import omp_ctx

if typing.TYPE_CHECKING:
    from omp4py.runtime.icvs import RunSched
    from omp4py.runtime.tasks.task import Task

# END_CYTHON_IMPORTS

__all__ = [
    "omp_get_active_level",
    "omp_get_ancestor_thread_num",
    "omp_get_cancellation",
    "omp_get_dynamic",
    "omp_get_level",
    "omp_get_max_active_levels",
    "omp_get_max_threads",
    "omp_get_nested",
    "omp_get_num_procs",
    "omp_get_num_threads",
    "omp_get_schedule",
    "omp_get_team_size",
    "omp_get_thread_limit",
    "omp_get_thread_num",
    "omp_in_parallel",
    "omp_sched_auto",
    "omp_sched_dynamic",
    "omp_sched_guided",
    "omp_sched_monotonic",
    "omp_sched_static",
    "omp_sched_t",
    "omp_set_dynamic",
    "omp_set_max_active_levels",
    "omp_set_nested",
    "omp_set_num_threads",
    "omp_set_schedule",
]


def omp_set_num_threads(num_threads: pyint) -> None:
    """Set the number of threads of the next parallel regions of the task.

    It affects the parallel regions that do not have a `num_threads` clause, by setting the first element of the
    `nthreads-var` ICV of the current task. The other threads of the team do not see the change.

    Args:
        num_threads (pyint): Number of threads. A value below 1 is not valid and the call has no effect.
    """
    if num_threads > 0:
        omp_ctx().own_icvs().nthreads[0] = num_threads


def omp_get_num_threads() -> pyint:
    """Get the number of threads in the team of the innermost enclosing parallel region.

    Returns:
        pyint: Size of the team, or 1 in the sequential part of the program (also in a region that has one thread).
    """
    return omp_ctx().icvs.team_size


def omp_get_max_threads() -> pyint:
    """Get an upper bound for the number of threads of the next parallel region.

    It is the number of threads that a `parallel` construct without `num_threads` clause would use if the task
    encountered it after this call: the first element of the `nthreads-var` ICV. It is not the size of the current team
    (see `omp_get_num_threads`): inside a region it is the number for the nested regions.

    Returns:
        pyint: Number of threads that the next parallel region can have.
    """
    return omp_ctx().icvs.nthreads[0]


def omp_get_thread_num() -> pyint:
    """Get the number of the calling thread in its team.

    The team is the one of the innermost enclosing parallel region.

    Returns:
        pyint: A number from 0 to `omp_get_num_threads() - 1`. The master thread of the team is 0, and so is the thread
        that runs the sequential part of the program.
    """
    return omp_ctx().thread_num


def omp_get_num_procs() -> pyint:
    """Get the number of processors that are available to the program.

    The number does not count the processors that the operating system does not let the process use (the ones out of
    its CPU affinity), and it can change while the program runs.

    Returns:
        pyint: Number of processors, at least 1.
    """
    return os.process_cpu_count() or 1


def omp_in_parallel() -> bool:
    """Check whether the call is inside an active parallel region.

    A region is active when its team has more than one thread, so a region that has only one thread (`num_threads(1)`,
    or one beyond the nesting limit) does not count. It is the same as `omp_get_active_level() > 0`.

    Returns:
        bool: `True` if an active parallel region encloses the call, `False` otherwise.
    """
    return omp_ctx().icvs.active_levels > 0


def omp_set_dynamic(dynamic_threads: bool) -> None:
    """Enable or disable the dynamic adjustment of the number of threads.

    With dynamic adjustment, the runtime may use fewer threads than requested in the parallel regions that the task
    encounters next. The routine sets the `dyn-var` ICV of the current task.

    Args:
        dynamic_threads (bool): `True` to enable the dynamic adjustment, `False` to disable it.
    """
    omp_ctx().own_icvs().dyn = dynamic_threads


def omp_get_dynamic() -> bool:
    """Check whether the dynamic adjustment of the number of threads is enabled.

    It is the value of the `dyn-var` ICV of the current task.

    Returns:
        bool: `True` if the dynamic adjustment is enabled, `False` otherwise.
    """
    return omp_ctx().icvs.dyn


def omp_get_cancellation() -> bool:
    """Check whether cancellation is enabled.

    It is the value of the `cancel-var` ICV, which belongs to the program and is set with the `OMP_CANCELLATION`
    environment variable.

    Returns:
        bool: `True` if cancellation is enabled, `False` otherwise.
    """
    return omp_ctx().icvs.global_vars.cancel


@deprecated("Use omp_set_max_active_levels instead")
def omp_set_nested(nested: bool) -> None:
    """Enable or disable nested parallelism (deprecated).

    Deprecated by OpenMP in favor of `omp_set_max_active_levels`. Nested parallelism is a limit on the number of active
    levels, so `True` removes the limit and `False` sets it to 1, which makes the nested regions run with one thread.

    Args:
        nested (bool): `True` to enable nested parallelism, `False` to disable it.
    """
    omp_ctx().icvs.device_vars.max_active_levels = 2**31 if nested else 1


@deprecated("Use omp_get_max_active_levels instead")
def omp_get_nested() -> bool:
    """Check whether nested parallelism is enabled (deprecated).

    Deprecated by OpenMP in favor of `omp_get_max_active_levels`. Nested parallelism is enabled when the limit of active
    levels is greater than 1.

    Returns:
        bool: `True` if nested parallelism is enabled, `False` otherwise.
    """
    return omp_ctx().icvs.device_vars.max_active_levels > 1


# OpenMP scheduling types
# BEGIN_CYTHON_IGNORE: conflict with pxd declarations
type omp_sched_t = pyint  # noqa: PYI042

omp_sched_static: omp_sched_t
omp_sched_dynamic: omp_sched_t
omp_sched_guided: omp_sched_t
omp_sched_auto: omp_sched_t
omp_sched_monotonic: omp_sched_t

_omp_sched2run: pyint_array
_run2omp_sched: pyint_array
# END_CYTHON_IGNORE


def omp_set_schedule(kind: omp_sched_t, chunk_size: pyint) -> None:
    """Set the schedule of the loops that use `schedule(runtime)`.

    The routine sets the `run-sched-var` ICV of the current task.

    Args:
        kind (omp_sched_t): One of `omp_sched_static`, `omp_sched_dynamic`, `omp_sched_guided` or `omp_sched_auto`,
            optionally combined with `omp_sched_monotonic` (`omp_sched_dynamic | omp_sched_monotonic`). A value that is
            not a schedule kind is ignored.
        chunk_size (pyint): Chunk size of `static`, `dynamic` and `guided`. A value below 1 selects the default chunk
            size. `auto` has no chunk size.
    """
    typekind: omp_sched_t = kind & ~omp_sched_monotonic
    if typekind < omp_sched_static or typekind > omp_sched_auto:
        return
    run_sched: RunSched = omp_ctx().own_icvs().run_sched
    run_sched.chunksize = chunk_size if chunk_size > 0 else -1
    run_sched.type = _omp_sched2run[typekind]
    run_sched.monotonic = typekind != kind


def omp_get_schedule() -> tuple[omp_sched_t, pyint]:
    """Get the schedule of the loops that use `schedule(runtime)`.

    It is the value of the `run-sched-var` ICV of the current task.

    Returns:
        tuple[omp_sched_t, pyint]: The kind of the schedule, which includes `omp_sched_monotonic` if it is monotonic,
        and its chunk size, which is -1 when it is the default one.
    """
    run_sched: RunSched = omp_ctx().icvs.run_sched
    kind: omp_sched_t = _run2omp_sched[run_sched.type - _run2omp_sched_offset]
    if run_sched.monotonic:
        kind |= omp_sched_monotonic
    return kind, run_sched.chunksize


def omp_get_thread_limit() -> pyint:
    """Get the maximum number of threads that the program can use.

    It is the value of the `thread-limit-var` ICV, which the `OMP_THREAD_LIMIT` environment variable sets. Without it,
    there is no limit in practice (2**31).

    Returns:
        pyint: Thread limit.
    """
    return omp_ctx().icvs.thread_limit


def omp_set_max_active_levels(max_active_levels: pyint) -> None:
    """Set the maximum number of nested active parallel regions.

    A region is active when its team has more than one thread. The regions that would be nested deeper than the limit
    are executed by one thread, and with a limit of 0 all the regions are. The limit belongs to the device, so it is
    the same for all the tasks, and it is meant to be set from the sequential part of the program.

    Args:
        max_active_levels (pyint): Maximum number of active levels. A negative value is ignored.
    """
    if max_active_levels >= 0:
        omp_ctx().icvs.device_vars.max_active_levels = max_active_levels


def omp_get_max_active_levels() -> pyint:
    """Get the maximum number of nested active parallel regions.

    It is the value of the `max-active-levels-var` ICV.

    Returns:
        pyint: Limit of active levels.
    """
    return omp_ctx().icvs.device_vars.max_active_levels


def omp_get_level() -> pyint:
    """Get the number of nested parallel regions that enclose the call.

    Every enclosing region counts, active or not, so a region that has one thread is a level.

    Returns:
        pyint: Nesting level (the `levels-var` ICV), 0 in the sequential part of the program.
    """
    return omp_ctx().icvs.levels


def omp_get_ancestor_thread_num(level: pyint) -> pyint:
    """Get the number of the ancestor of the calling thread at a nesting level.

    Level 0 is the sequential part of the program, level 1 is the outermost parallel region, and so on. At the level
    `omp_get_level()` the ancestor is the calling thread itself.

    Args:
        level (pyint): Nesting level, from 0 to `omp_get_level()`.

    Returns:
        pyint: Number of the ancestor in its team (0 for level 0), or -1 if the level does not exist.
    """
    task: Task | None = _task_of_level(level)
    return -1 if task is None else task.thread_num


def omp_get_team_size(level: pyint) -> pyint:
    """Get the size of the team that the ancestor of the calling thread belongs to at a nesting level.

    Args:
        level (pyint): Nesting level, from 0 to `omp_get_level()`.

    Returns:
        pyint: Number of threads of the team of that level (1 for level 0, and `omp_get_num_threads()` for the level
        `omp_get_level()`), or -1 if the level does not exist.
    """
    task: Task | None = _task_of_level(level)
    return -1 if task is None else task.env.data.team_size


def _task_of_level(level: pyint) -> Task | None:
    """Find the task that the encountering thread had at a nesting level.

    The tasks of a thread are linked to the one of the thread that created its team, so going up the chain gives
    the ancestors of the current thread. The task of the level has the thread number and the team size of the
    ancestor in the team of that level.

    Args:
        level (pyint): Nesting level, from 0 (the initial task) to `omp_get_level()`.

    Returns:
        Task | None: The task at that level, or None if the level does not exist.
    """
    ctx = omp_ctx()
    if level < 0 or level > ctx.icvs.levels:
        return None
    task: Task | None = ctx.task
    while task is not None:
        if task.env.data.levels == level:
            return task
        task = task._return_to  # noqa: SLF001
    return None


def omp_get_active_level() -> pyint:
    """Get the number of nested active parallel regions that enclose the call.

    A region is active when its team has more than one thread, so this number is lower than `omp_get_level()` when some
    enclosing region has only one.

    Returns:
        pyint: Number of active levels (the `active-levels-var` ICV).
    """
    return omp_ctx().icvs.active_levels


# Initializations
omp_sched_static = 1
omp_sched_dynamic = 2
omp_sched_guided = 3
omp_sched_auto = 4
omp_sched_monotonic = 0x80000000

_omp_sched2run = new_pyint_array(5)
_omp_sched2run[omp_sched_static] = ord("s")
_omp_sched2run[omp_sched_dynamic] = ord("d")
_omp_sched2run[omp_sched_guided] = ord("g")
_omp_sched2run[omp_sched_auto] = ord("a")

_run2omp_sched_offset = ord("a")
_run2omp_sched = new_pyint_array(25)
_run2omp_sched[_omp_sched2run[omp_sched_static] - _run2omp_sched_offset] = omp_sched_static
_run2omp_sched[_omp_sched2run[omp_sched_dynamic] - _run2omp_sched_offset] = omp_sched_dynamic
_run2omp_sched[_omp_sched2run[omp_sched_guided] - _run2omp_sched_offset] = omp_sched_guided
_run2omp_sched[_omp_sched2run[omp_sched_auto] - _run2omp_sched_offset] = omp_sched_auto

if cython.compiled:  # export module global variables
    globals()["omp_sched_t"] = type(omp_sched_static)
    globals()["omp_sched_static"] = omp_sched_static
    globals()["omp_sched_dynamic"] = omp_sched_dynamic
    globals()["omp_sched_guided"] = omp_sched_guided
    globals()["omp_sched_auto"] = omp_sched_auto
    globals()["omp_sched_monotonic"] = omp_sched_monotonic
