"""Thread-local task context management for the `omp4py` runtime.

This module defines the high-level thread-local context used by the
`omp4py` runtime to store per-thread execution state.

The context is represented by the `TaskContext` class, which encapsulates
all runtime information (e.g., ICVs). A thread-local instance of this
context is created on demand using the low-level thread-local
infrastructure.

The `context_init` function is registered as the initialization routine
for the underlying thread-local storage. It creates a new `TaskContext`
instance, initializes its internal state, and stores it in thread-local
storage.

Other modules must use `omp_ctx()` to safely access the current thread's
context. This ensures proper initialization and avoids direct interaction
with the low-level thread-local API.
"""

from __future__ import annotations

import typing

# BEGIN_CYTHON_IMPORTS
from omp4py.runtime.icvs import Data, ICVRef, defaults
from omp4py.runtime.lowlevel import threadlocal
from omp4py.runtime.lowlevel.mutex import owner_set
from omp4py.runtime.tasks.task import SharedContext, Task, TPrivRef

if typing.TYPE_CHECKING:
    from omp4py.runtime.lowlevel.numeric import pyint

# END_CYTHON_IMPORTS

# BEGIN_CYTHON_IGNORE
__all__ = ["TaskContext", "omp_ctx"]
# END_CYTHON_IGNORE


class TaskContext:
    """Container for per-thread runtime state.

    Attributes:
        icvs (Data): Internal control variables for the runtime.
        task (Task): The currently executing task.
        thread_num (pyint): Number of the thread in the team of its current parallel region.
        depth (pyint): Number of tasks that the thread has started inside the call that created them (see
            `tasks/scheduler`), to keep the stack from growing without limit.
        tpvars (list[TPrivRef]): The `threadprivate` variables stored in the runtime state.
        all_tpvars (list[list[TPrivRef]] | None): Collection of thread-private
            variables for all threads, preserved beyond thread team lifetime.
    """
    icvs: Data
    task: Task
    thread_num: pyint
    depth: pyint
    tpvars: list[TPrivRef]
    all_tpvars: list[list[TPrivRef]] | None

    @staticmethod
    def new(task: Task, tpvars: list[TPrivRef]) -> TaskContext:
        """Create a new `TaskContext`.

        Args:
            task (Task): The first executing task.
            tpvars (list[TPrivRef]): The `threadprivate` variables.

        Returns:
            TaskContext: Container for per-thread runtime state.
        """
        obj: TaskContext = TaskContext.__new__(TaskContext)
        obj.task = task
        obj.icvs = task.env.data
        obj.thread_num = 0
        obj.depth = 0
        obj.tpvars = tpvars
        obj.all_tpvars = None
        return obj

    def push(self, task: Task) -> None:
        """Switch to a new task, saving the current one.

        The given task becomes the currently executing task. The previous
        task is stored so that execution can be resumed later via `pop()`.
        The task takes the number that the thread has in its team, which is
        the one of the context. The task also becomes the owner of the
        mutexes that the thread acquires. Whoever starts the implicit task
        of a thread in a new team has to set it in the context first.

        Args:
            task (Task): The task to switch to.
        """
        task._return_to = self.task # noqa: SLF001
        self.task = task
        self.icvs = task.env.data
        task.thread_num = self.thread_num
        owner_set(task.env)

    def own_icvs(self) -> Data:
        """Get the ICVs of the current task so that they can be modified.

        A task that is created inherits the ICVs of the task that creates it, and it does so without copying them: both
        hold the same `Data`, which is marked as shared. Nobody modifies a shared `Data`. The one that wants to change
        an ICV calls this method, which gives a copy of its own to the current task and leaves the original as it was,
        so the tasks that were created before see the values that the ICVs had when they were created. The copy is
        put in the `ICVRef` of the task, which the worksharing constructs that it contains share, so they see it too.

        Returns:
            Data: The ICVs of the current task, which nobody else holds.
        """
        icvs: Data = self.icvs
        if icvs.shared:
            icvs = icvs.copy()
            self.task.env.data = icvs
            self.icvs = icvs
        return icvs

    def pop(self) -> None:
        """Restore the previously executing task.

        If a previous task was saved by `push()`, it is restored as the
        currently executing task along with its associated runtime state.
        The thread gets back the number that it had in the team of the restored task.
        """
        previous: Task | None = self.task._return_to # noqa: SLF001
        if previous is not None:
            self.task = previous
            self.icvs = previous.env.data
            self.thread_num = previous.thread_num
            owner_set(previous.env)


class ImplicitTask(Task):
    """Implicit task created for the initial thread and non-OpenMP created threads.

    This task represents the default execution context when no explicit task
    has been created by the OpenMP runtime.
    """

    @staticmethod
    def new() -> ImplicitTask:
        """Create a new implicit task instance.

        Returns:
            ImplicitTask: A newly initialized implicit task with a shared
            context and default internal control variables (ICVs).
        """
        obj: ImplicitTask = ImplicitTask.__new__(ImplicitTask)
        obj._new_task(SharedContext.new(), ICVRef.new(defaults.copy()), None, None)
        return obj


def context_init() -> None:
    """Initialize the thread-local task context.

    This function is used as the initialization hook for the underlying
    thread-local storage. It creates a new `TaskContext` instance,
    initializes it with default internal control variables, and stores it
    in thread-local storage.
    """
    ctx = TaskContext.new(ImplicitTask.new(), [])
    threadlocal.threadlocal_set(ctx)
    owner_set(ctx.task.env)


threadlocal.threadlocal_init = context_init


# BEGIN_CYTHON_IGNORE
def omp_ctx() -> TaskContext:
    """Return the current thread's task context.

    This function provides safe access to the thread-local `TaskContext`.
    It ensures that the context has been properly initialized before
    being returned.

    Returns:
        TaskContext: The current thread's context instance.
    """
    return typing.cast("TaskContext", threadlocal.threadlocal_get())


# END_CYTHON_IGNORE
