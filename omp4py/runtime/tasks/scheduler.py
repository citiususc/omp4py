"""Scheduling of the explicit tasks of a team.

This module has the two operations that make the tasks run:

- `spawn` is what a `task` construct does: it creates the task and queues it in the queue of the thread, or executes
  it at once when it cannot be deferred.
- `barrier_wait` is what the threads of a team do in a barrier: they wait for each other, and while they wait they
  execute the tasks that the team has queued, until no task is left.

The queues, the barrier and the way the threads sleep are in `Team` (`workqueue/team`), which knows nothing about
tasks. This module is the part that does: it executes the tasks that the team gives it.
"""

from __future__ import annotations

import typing

import cython

# BEGIN_CYTHON_IMPORTS
from omp4py.runtime.lowlevel.atomic import AtomicInt
from omp4py.runtime.lowlevel.cpu import cpu_yield
from omp4py.runtime.tasks.context import omp_ctx
from omp4py.runtime.tasks.explicit import ExplicitTask, execute
from omp4py.runtime.workqueue.team import Epoch, Team

if typing.TYPE_CHECKING:
    from omp4py.runtime.lowlevel.numeric import pyint
    from omp4py.runtime.tasks.context import TaskContext
    from omp4py.runtime.tasks.task import Task

# END_CYTHON_IMPORTS

# BEGIN_CYTHON_IGNORE
__all__ = ["barrier_wait", "spawn", "taskwait", "taskyield"]
# END_CYTHON_IGNORE

MAX_DEPTH = 100
"""Most tasks that a thread starts one inside the other when the queue is full."""


def spawn(f: typing.Callable[[], None], undeferred: bool, is_final: bool, priority: pyint, untied: bool) -> None:  # noqa: ARG001, FBT001
    """Create a task and queue it, or execute it at once.

    The task is executed at once, by the thread that creates it, when the construct has `if(false)` (`undeferred`),
    when it is created by a final task, when the team has one thread, and when the queue of the thread is full (the
    throttling of the LLVM OpenMP runtime) unless the thread is already `MAX_DEPTH` tasks deep. A thread that is that
    deep would grow the stack, so it queues the task over the limit of the queue.

    Args:
        f (Callable[[], None]): Code of the task.
        undeferred (bool): `True` if the `if` clause of the construct is false.
        is_final (bool): Value of the `final` clause.
        priority (pyint): Value of the `priority` clause.
        untied (bool): Value of the `untied` clause. It is ignored: every task is tied, which is what the standard
            allows, because a task that has started always ends in the thread that started it. The parameter is here
            so that the code that is generated for the construct keeps the clause.
    """
    ctx: TaskContext = omp_ctx()
    parent: Task = ctx.task
    included: bool = undeferred or parent.is_final
    task: ExplicitTask = ExplicitTask.new(ctx, f, is_final, priority)
    team: Team | None = parent.team
    if included or team is None:
        execute(ctx, task)
    elif not team.push(ctx.thread_num, task):  # the queue is full
        if ctx.depth < MAX_DEPTH:
            ctx.depth += 1
            execute(ctx, task)
            ctx.depth -= 1
        else:
            team.grow(ctx.thread_num)
            team.push(ctx.thread_num, task)


def taskwait() -> None:
    """Wait for the tasks that the current task has created (not for their descendants), executing tasks meanwhile.

    While the task waits, its thread can start only descendants of it, which is what the standard allows (a task that
    starts in the thread is on top of the one that waits, and the waiting task cannot go on until it ends). The tasks
    that the current task created and that nobody has started are in the queue of this thread, above the mark that
    `Task.children_base` keeps, so those are the first ones that the thread takes. When there are none, it steals
    from the other threads a task that descends from the current one, which helps the threads that run the children
    that were taken. When there is nothing, it waits, and the last child that ends wakes this thread up.
    """
    ctx: TaskContext = omp_ctx()
    task: Task = ctx.task
    children: AtomicInt | None = task.children
    if children is None or children.get() == 0:  # before the team, which every thread shares (see `spawn`)
        return
    team: Team | None = task.team
    if team is None:
        return
    tid: pyint = ctx.thread_num
    active: bool = ctx.icvs.device_vars.wait_policy_active
    spins: pyint = 0
    waiting: object
    while children.get() != 0:
        waiting = team.pop_above(tid, task.children_base)
        if waiting is None:
            waiting = team.steal_descendant(tid, task)
        if waiting is None:
            spins = team.wait_children(tid, children, spins, active, task)
        else:
            execute(ctx, cython.cast(ExplicitTask, waiting))
            spins = 0


def taskyield() -> None:
    """Let the thread execute another task, if there is one that the current task allows, and come back.

    It is one turn of the loop of `taskwait` that does not wait: a task cannot be suspended and go on in another
    thread, so the task that is executed runs on top of the current one and ends before this function returns. For
    that reason it can be only a descendant of the current task (see `taskwait`). A task that has not created any
    task has no descendant, and the thread only yields the processor.
    """
    ctx: TaskContext = omp_ctx()
    task: Task = ctx.task
    team: Team | None = task.team
    if team is None:
        return
    waiting: object = None
    if task.children is not None:
        tid: pyint = ctx.thread_num
        waiting = team.pop_above(tid, task.children_base)
        if waiting is None:
            waiting = team.steal_descendant(tid, task)
    if waiting is None:
        cpu_yield()
    else:
        execute(ctx, cython.cast(ExplicitTask, waiting))


def barrier_wait(ctx: TaskContext) -> None:
    """Wait until all the threads of the team have arrived and there is no task left, executing tasks meanwhile.

    Args:
        ctx (TaskContext): Context of the thread, whose current task is the one that encountered the barrier.
    """
    team: Team | None = ctx.task.team
    if team is None:  # one thread: its tasks have been executed at once
        return
    number: pyint = team.generation()
    if not team.wait(number, team.arrive()):  # a task has been queued: the barrier ends when none is left
        _run_tasks(ctx, team, number)


def _run_tasks(ctx: TaskContext, team: Team, number: pyint) -> None:
    """Execute tasks in a barrier until the barrier ends.

    Args:
        ctx (TaskContext): Context of the thread.
        team (Team): The team.
        number (pyint): Number of the barrier.
    """
    tid: pyint = ctx.thread_num
    epoch: Epoch = team.epoch(number)
    active: bool = ctx.icvs.device_vars.wait_policy_active
    finished: bool = False
    spins: pyint = 0
    task: object
    children: AtomicInt | None
    while not team.ended(number):
        task = team.pop(tid)
        if task is None:
            task = team.steal(tid, epoch, finished)
        if task is not None:
            finished = False  # `steal` has counted the thread as unfinished again
            execute(ctx, cython.cast(ExplicitTask, task))
            spins = 0
            continue
        children = ctx.task.children
        if not finished and (children is None or children.get() == 0):  # no task of this thread runs somewhere else
            finished = True
            epoch.unfinished.sub(1)
        if epoch.unfinished.get() == 0:  # every thread has arrived and nothing is running or queued
            team.finish(number, epoch)
        else:
            spins = team.idle(tid, number, epoch, spins, active, finished, children)
