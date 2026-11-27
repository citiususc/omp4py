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
from omp4py.runtime.tasks.context import omp_ctx
from omp4py.runtime.tasks.explicit import ExplicitTask, execute
from omp4py.runtime.workqueue.team import Epoch, Team

if typing.TYPE_CHECKING:
    from omp4py.runtime.lowlevel.numeric import pyint
    from omp4py.runtime.tasks.context import TaskContext
    from omp4py.runtime.tasks.task import Task

# END_CYTHON_IMPORTS

# BEGIN_CYTHON_IGNORE
__all__ = ["barrier_wait", "spawn"]
# END_CYTHON_IGNORE

MAX_DEPTH = 100
"""Most tasks that a thread starts one inside the other when the queue is full."""


def spawn(f: typing.Callable[[], None], undeferred: bool, is_final: bool, priority: pyint) -> None:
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
