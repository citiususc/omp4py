"""Explicit tasks of the `omp4py` runtime.

An explicit task is the one that a `task` construct creates (and the ones that `taskloop` creates): a block of code
that any thread of the team can execute, now or later, with the data environment of the task that creates it.

This module defines the descriptor of the task (`ExplicitTask`), which is created by the thread that encounters the
construct, and `execute`, which runs it in the thread that gets it, either the same one (an undeferred task, or one
that could not be queued) or another one (one that was stolen). The queues, the pool that runs them and the constructs
that wait for them (`taskwait`, `taskgroup`) are built on this.
"""

from __future__ import annotations

import typing
from collections.abc import Callable

import cython

# BEGIN_CYTHON_IMPORTS
from omp4py.runtime.icvs import ICVRef
from omp4py.runtime.lowlevel.atomic import AtomicInt
from omp4py.runtime.tasks.task import Task
from omp4py.runtime.workqueue.team import Team

if typing.TYPE_CHECKING:
    from omp4py.runtime.icvs import Data
    from omp4py.runtime.lowlevel.numeric import pyint
    from omp4py.runtime.tasks.context import TaskContext

# END_CYTHON_IMPORTS

# BEGIN_CYTHON_IGNORE
__all__ = ["ExplicitTask", "execute"]
# END_CYTHON_IGNORE


class ExplicitTask(Task):
    """Descriptor of an explicit task.

    The task shares the shared context and the team of the task that creates it, and it inherits its ICVs without
    copying them (see `TaskContext.own_icvs`).

    Attributes:
        f (Callable[[], None]): Code of the task.
        parent (Task): Task that created this one, which counts it among its unfinished children.
        priority (pyint): Value of the `priority` clause, not above `max-task-priority-var`.
    """

    f: Callable[[], None]
    parent: Task
    priority: pyint

    def descends_from(self, ancestor: Task) -> bool:
        """Tell whether this task is a descendant of another one, which the queues ask before they give it away.

        Args:
            ancestor (Task): The task that may contain it.

        Returns:
            bool: `True` if it was created, directly or not, by `ancestor`. See `_descends`.
        """
        return _descends(self, ancestor)

    @staticmethod
    def new(ctx: TaskContext, f: Callable[[], None], is_final: bool, priority: pyint) -> ExplicitTask:
        """Create the descriptor of a task, as the thread that encounters the construct.

        The new task counts as an unfinished child of the current task and, if there is one, of the innermost
        `taskgroup` region. The ICVs that the current task has are marked as shared, so it makes a copy before it
        changes any of them and the new task keeps the values that they have now.

        Args:
            ctx (TaskContext): Context of the thread that encounters the construct.
            f (Callable[[], None]): Code of the task.
            is_final (bool): Value of the `final` clause. The task is also final if its parent is.
            priority (pyint): Value of the `priority` clause.

        Returns:
            ExplicitTask: Task that has not started.
        """
        parent: Task = ctx.task
        icvs: Data = ctx.icvs
        if not icvs.shared:  # nobody modifies them from now on: the one that wants to takes a copy
            icvs.shared = True
        obj: ExplicitTask = ExplicitTask.__new__(ExplicitTask)
        obj._new_task(parent.shared, ICVRef.new(icvs), parent.team, parent)
        obj.f = f
        obj.parent = parent
        obj.is_final = obj.is_final or is_final
        obj.priority = min(priority, icvs.global_vars.max_task_priority)
        parent.child_counter().add(1)
        if obj.group is not None:
            obj.group.count.add(1)
        return obj


def _descends(task: ExplicitTask, ancestor: Task) -> bool:
    """Tell whether a task is a descendant of another one.

    It goes up by the creator of the task, only as many levels as the tasks are apart (`depth`). It does not go up
    through the tasks of a worksharing construct or the first task of a thread, which have no link to their creator:
    then the answer is `False`, even if the task could be a descendant. A wrong `False` only makes a thread wait.

    Args:
        task (ExplicitTask): The task.
        ancestor (Task): The task that may contain it.

    Returns:
        bool: `True` if `task` was created, directly or not, by `ancestor` (the same task of OpenMP, not a task of a
        worksharing construct that it contains).
    """
    p: Task = task
    depth: pyint = ancestor.depth
    while p.depth > depth:
        if not isinstance(p, ExplicitTask):
            return False
        p = cython.cast(ExplicitTask, p).parent
    return p.env is ancestor.env


def execute(ctx: TaskContext, task: ExplicitTask) -> None:
    """Execute a task in the current thread.

    The task is the current one while its code runs. When it ends, the previous task is restored and the task is
    counted as finished. The code of the task must not raise exceptions: the standard requires the program to catch
    in the task the ones that it throws, so nothing is checked here.

    Args:
        ctx (TaskContext): Context of the thread that executes the task.
        task (ExplicitTask): Task to execute. It has not started and nobody else executes it.
    """
    ctx.push(task)
    task.f()
    ctx.pop()
    finish(task)


def finish(task: ExplicitTask) -> None:
    """Count a task as finished.

    First in its parent, which can be waiting at a `taskwait`, and then in its `taskgroup`, like the LLVM OpenMP
    runtime does.

    Args:
        task (ExplicitTask): Task that has ended.
    """
    parent: Task = task.parent
    children: AtomicInt = cython.cast(AtomicInt, parent.children)
    if children.sub(1) == 0:  # the thread of the parent may be asleep waiting for this
        team: Team | None = parent.team
        if team is not None:
            team.wake(parent.thread_num)
    if task.group is not None:
        task.group.count.sub(1)
