"""Base task and synchronization primitives for the `omp4py` runtime.

This module defines the fundamental execution unit (`Task`) used to define
all runtime constructs in the OpenMP-like execution model implemented by
`omp4py`.

It also provides shared execution state management (`SharedContext`)
and the `Team` of a parallel region (queues of tasks and barrier), which the
tasks of the region share.
"""

from __future__ import annotations

import os
import sys
import typing

import cython

# BEGIN_CYTHON_IMPORTS
from omp4py.runtime.lowlevel.atomic import AtomicInt, AtomicObject
from omp4py.runtime.workqueue.team import Team

if typing.TYPE_CHECKING:
    from omp4py.runtime.icvs import ICVRef
    from omp4py.runtime.lowlevel.numeric import pyint



# END_CYTHON_IMPORTS

# BEGIN_CYTHON_IGNORE
__all__ = ["SharedContext", "TPrivRef", "Task", "instanceof", "same_class"]


def same_class(obj1: object, obj2: object) -> bool:
    """Check whether two objects belong to the same runtime class.

    This function is used to validate that all threads execute consistent
    structured blocks, as required by the OpenMP execution model.

    Args:
        obj1 (object): First object.
        obj2 (object): Second object.

    Returns:
        bool: True if both objects are instances of the same class.
    """
    return obj1.__class__ == obj2.__class__

def instanceof(obj: object, cls: type[object]) -> bool:
    """Check whether an object belongs to a class.

    This function is used to validate that all threads execute consistent
    structured blocks, as required by the OpenMP execution model.

    Args:
        obj (object): The object to check.
        cls (type[object]): The class to compare against.

    Returns:
        bool: True if the object is an instance of the class.
    """
    return isinstance(obj, cls)

# END_CYTHON_IGNORE


class Task:
    """Base execution unit for all runtime tasks in `omp4py`.

    A `Task` represents the fundamental unit of execution in the runtime.
    All higher-level constructs (e.g., parallel regions) are built on top
    of this abstraction.

    Attributes:
        _return_to (Task | None): Previous task to restore after execution.
        depth (pyint): Number of tasks of OpenMP that contain this one (0 for the first task of a thread). The tasks
            of a worksharing construct have the depth of the task that contains them. A task that waits uses it to
            know whether another task can descend from it (see `ExplicitTask.descends_from`).
        children_base (pyint): Mark of the queue of the thread when the first child was created: the tasks that the
            thread queues from then on, while this task runs in it, are descendants of this task (see
            `Team.pop_above`).
        group (TaskGroup | None): Innermost `taskgroup` region that the task is executing, if any. The tasks that it
            creates belong to it.
        children (AtomicInt | None): Number of tasks created by this task that have not finished. It is created when
            the first one is created, by the thread that executes this task.
        is_final (bool): Tells that the task is a final task: the tasks that it creates are executed at once.
        thread_num (pyint): Number that the thread that executes the task has in its team. It is set when a thread
            starts the task, from the context, and it is only valid while the task is being executed.
        shared (SharedContext): Shared execution state across threads.
        env (ICVRef): Reference to the internal control variables of the task. The worksharing constructs that the
            task contains share it, so they have the same ICVs.
        team (Team | None): What the threads of the team share (queues of tasks, barrier). A team of one thread has
            none: it executes its tasks at once and has nobody to wait for.
    """

    _return_to: Task | None
    group: TaskGroup | None
    children: AtomicInt | None
    children_base: pyint
    depth: pyint
    is_final: bool
    thread_num: pyint
    shared: SharedContext
    env: ICVRef
    team: Team | None

    def _new_task(self, shared: SharedContext, env: ICVRef, team: Team | None, parent: Task | None) -> None:
        """Initialize a new task instance.

        This method sets up the execution context for a task, including
        shared state, internal control variables and the team. A task that is created inside another one inherits
        its `taskgroup` region and whether it is final. If it has the same ICVs as the other (a worksharing
        construct, which is part of the task that contains it) the tasks that it creates are children of that task,
        and they are counted together; otherwise it is a task of its own and it counts its children.

        Args:
            shared (SharedContext): Shared execution context.
            env (ICVRef): Reference to the internal control variables.
            team (Team | None): Team of the task.
            parent (Task | None): Task that is executing when this one is created, `None` for the first task of a
                thread.
        """
        self._return_to = None
        self.group = None if parent is None else parent.group
        self.children = None
        self.children_base = 0
        self.depth = 0
        if parent is not None:
            self.depth = parent.depth + 1
            if env is parent.env:  # the same task of OpenMP: they count their children together
                self.children = parent.child_counter()
                self.children_base = parent.children_base
                self.depth = parent.depth
        self.is_final = False if parent is None else parent.is_final
        self.thread_num = 0
        self.shared = shared
        self.env = env
        self.team = team

    def child_counter(self) -> AtomicInt:
        """Get the counter of the unfinished children of the task, which is created the first time.

        Only the thread that executes the task creates its children, so the counter is created without any
        synchronization. The threads that finish a child find it already created.

        Returns:
            AtomicInt: Number of tasks created by this task that have not finished.
        """
        children: AtomicInt | None = self.children
        if children is None:
            children = AtomicInt.new(0)
            self.children = children
            if self.team is not None:  # until now the thread has not queued anything for this task
                self.children_base = self.team.tail(self.thread_num)
        return children


class TaskGroup:
    """Region of a `taskgroup` construct, which waits for the tasks created in it and their descendants.

    Attributes:
        count (AtomicInt): Number of tasks of the group that have not finished.
        parent (TaskGroup | None): `taskgroup` region that was the innermost one when this started.
    """

    count: AtomicInt
    parent: TaskGroup | None

    @staticmethod
    def new(parent: TaskGroup | None) -> TaskGroup:
        """Create the region of a `taskgroup` construct.

        Args:
            parent (TaskGroup | None): Innermost `taskgroup` region of the task, if any.

        Returns:
            TaskGroup: Region without tasks.
        """
        obj: TaskGroup = TaskGroup.__new__(TaskGroup)
        obj.count = AtomicInt.new(0)
        obj.parent = parent
        return obj


class SharedItem:
    """Node in a lock-free shared state chain.

    Each `SharedItem` represents a value in a linked structure used by
    `SharedContext` to propagate shared data across threads in a
    deterministic manner.

    Attributes:
        value (object): Stored shared value.
        next (AtomicObject[SharedItem]): Atomic pointer to next node.
    """
    value: object
    next: AtomicObject[SharedItem]

    @staticmethod
    def new(value: object) -> SharedItem:
        """Create a new shared item node.

        Args:
            value (object): Value to store.

        Returns:
            SharedItem: Newly created shared node.
        """
        obj: SharedItem = SharedItem.__new__(SharedItem)
        obj.value = value
        obj.next = AtomicObject.new()
        return obj


class SharedContext:
    """Lock-free shared execution context for runtime state propagation.

    This structure provides a deterministic mechanism to synchronize
    shared values across threads in a parallel region.

    Attributes:
        _current (AtomicObject[SharedItem]): Pointer to current shared value.
    """
    _current: AtomicObject[SharedItem]

    @staticmethod
    def new() -> SharedContext:
        """Create a new shared context.

        Returns:
            SharedContext: Fresh shared execution context.
        """
        obj: SharedContext = SharedContext.__new__(SharedContext)
        obj._current = SharedItem.new(None).next
        return obj

    def mirror(self) -> SharedContext:
        """Create a new SharedContext referencing the same underlying shared state.

        This method is used to initialize per-thread contexts that share the same
        global state, but maintain independent progression through the internal
        shared chain.

        Returns:
            SharedContext: A new context instance sharing the same underlying
            shared state.
        """
        obj: SharedContext = SharedContext.__new__(SharedContext)
        obj._current = self._current
        return obj

    def get(self, cls: type[object]) -> object:
        """Retrieve a shared value across threads.

        This method returns the canonical shared object if it has already been
        initialized and matches the expected class.

        It is designed to be fast in the common case where the shared value
        is already available, avoiding unnecessary synchronization or creation.

        If the shared value does not exist, is invalid, or does not match the
        expected class, `None` is returned. In that case, the caller is expected
        to fall back to `sync()` to initialize or synchronize the value.

        Args:
            cls (type[object]): Expected class of the shared value.

        Returns:
            object | None: The shared canonical value if it exists and matches
            the expected class; otherwise `None`.
        """
        shared : SharedItem | None =self._current.get()
        if shared is None:
            return None
        stored = cython.cast(SharedItem, self._current.get())
        self._current = stored.next
        if not instanceof(stored.value, cls):
            return None # Simulate an empty value to delegate to the sync function
        return stored.value

    def sync(self, obj: object) -> object:
        """Synchronize a shared value across threads.

        This method ensures that all threads agree on the same value for
        a shared object. The first thread to set the value defines it,
        and subsequent threads must observe a consistent type/class.

        If inconsistency is detected, the runtime aborts execution.

        Args:
            obj (object): Proposed shared value.

        Returns:
            object: The canonical shared value.

        Raises:
            SystemExit: If inconsistent execution is detected across threads.
        """
        if self._current.get() is None and self._current.set(shared := SharedItem.new(obj)):
            self._current = shared.next
            return obj
        stored = cython.cast(SharedItem, self._current.get())
        self._current = stored.next
        if not same_class(obj, stored.value):
            print(  # noqa: T201
                "error: inconsistent directive execution detected\n"
                "All threads must follow the same structured block according to the OpenMP specification.\n"
                "Aborting program.",
                file=sys.stderr,
            )
            os._exit(1)
        return stored.value


class TPrivRef:
    """Container for a thread-private value reference.

    Each instance holds the value associated with a thread-private
    variable for a specific thread context.
    """

    v: object

    @staticmethod
    def new() -> TPrivRef:
        """Create an empty thread-private reference.

        Returns:
            TPrivRef: A new reference initialized with `None`.
        """
        obj: TPrivRef = TPrivRef.__new__(TPrivRef)
        obj.v = None
        return obj
