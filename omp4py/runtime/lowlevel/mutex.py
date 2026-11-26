"""Basic synchronization primitives used by the `omp4py` runtime.

This module provides simple wrappers around Python's `threading`
synchronization objects. These wrappers expose a small and consistent
API used by the runtime and mirror the primitives used in the compiled
runtime implementation.

The following primitives are defined:

- `Mutex`: Non-reentrant mutual exclusion lock.
- `RMutex`: Reentrant mutual exclusion lock.
- `Event`: Thread synchronization event used for signaling.

"""

from __future__ import annotations

import threading
import typing

from omp4py.runtime.lowlevel import threadlocal

if typing.TYPE_CHECKING:
    from omp4py.runtime.lowlevel.numeric import pyint

__all__ = ["Event", "Mutex", "RMutex", "owner_get", "owner_set"]


class Mutex:
    """Non-reentrant mutual exclusion lock."""

    _lock: threading.Lock

    @staticmethod
    def new() -> Mutex:
        """Create a new `Mutex`.

        Returns:
            Mutex: New mutex instance.
        """
        return Mutex()

    def __init__(self) -> None:
        """Initialize the mutex."""
        self._lock = threading.Lock()

    def lock(self) -> None:
        """Acquire the mutex."""
        self._lock.acquire()

    def unlock(self) -> None:
        """Release the mutex."""
        self._lock.release()

    def test(self) -> bool:
        """Attempt to acquire the mutex without blocking.

        Returns:
            bool: `True` if the lock was acquired.
        """
        return self._lock.acquire(blocking=False)

    def locked(self) -> bool:
        """Tell whether some thread holds the mutex.

        Returns:
            bool: `True` if the mutex is acquired.
        """
        return self._lock.locked()

    def __enter__(self) -> None:
        """Enter the mutex context."""
        self.lock()

    def __exit__(self, *_) -> bool:  # noqa: ANN002
        """Exit the mutex context.

        Returns:
            bool: Returns `False` to propagate any exception.
        """
        self.unlock()
        return False


_owner_local: threading.local = threading.local()


def owner_set(owner: object) -> None:
    """Set the task that the calling thread is executing, which is the owner of the `RMutex` that it acquires.

    Whoever changes the current task of the thread calls it.

    Args:
        owner (object): Object that identifies the task (the same for the constructs that share it).
    """
    _owner_local.value = owner


def owner_get() -> object:
    """Give the object that identifies the task that calls, the one that `owner_set` received.

    A thread that has not run any task yet has no context: asking for it creates the context, which sets the owner.

    Returns:
        object: The owner set by `owner_set`.
    """
    owner: object | None = getattr(_owner_local, "value", None)
    if owner is None:
        threadlocal.threadlocal_get()
        owner = _owner_local.value
    return owner


class RMutex:
    """Reentrant mutual exclusion lock whose owner is the task that calls.

    The mutex belongs to a task, not to the thread that acquires it: the context of the thread keeps the current task
    (see `owner_set`), and the owners are compared by identity. The owner can acquire the mutex again, and the
    other tasks wait until it has been released as many times as it was acquired. While the mutex is held it keeps a
    reference to the owner, so no other object can take its place.
    """

    _lock: threading.Lock
    _owner: object | None
    _level: pyint

    @staticmethod
    def new() -> RMutex:
        """Create a new `RMutex`.

        Returns:
            RMutex: New reentrant mutex instance.
        """
        return RMutex()

    def __init__(self) -> None:
        """Initialize the reentrant mutex."""
        self._lock = threading.Lock()
        self._owner = None
        self._level = 0

    def lock(self) -> bool:
        """Acquire the mutex, or acquire it again if the calling task already holds it.

        Returns:
            bool: `True` if the calling task held the mutex already (the acquisition only raised the count).
        """
        owner: object = owner_get()
        if self._owner is owner:
            self._level += 1
            return True
        self._lock.acquire()
        self._owner = owner  # only the owner changes these two
        self._level = 1
        return False

    def unlock(self) -> None:
        """Release the mutex once. The caller has to be the owner, which is not checked."""
        self._level -= 1
        if self._level == 0:
            self._owner = None
            self._lock.release()

    def test(self) -> int:
        """Attempt to acquire the mutex without blocking.

        Returns:
            int: 0 if the mutex is not available, 1 if it was acquired, 2 if the calling task held it already (the
            acquisition only raised the count).
        """
        owner: object = owner_get()
        if self._owner is owner:
            self._level += 1
            return 2
        if self._lock.acquire(blocking=False):
            self._owner = owner
            self._level = 1
            return 1
        return 0

    def level(self) -> pyint:
        """Get the number of times that the owner of the mutex has acquired it.

        Returns:
            pyint: Nesting count. It only makes sense for the owner of the mutex.
        """
        return self._level

    def locked(self) -> bool:
        """Tell whether some task holds the mutex.

        Returns:
            bool: `True` if a task has acquired the mutex, whichever it is.
        """
        return self._lock.locked()

    def owned(self) -> bool:
        """Tell whether the calling task holds the mutex.

        Returns:
            bool: `True` if the calling task has acquired the mutex.
        """
        return self._owner is owner_get()


class Event:
    """Thread synchronization event used for signaling."""

    _event: threading.Event

    @staticmethod
    def new() -> Event:
        """Create a new `Event`.

        Returns:
            Event: New event instance.
        """
        return Event()

    def __init__(self) -> None:
        """Initialize the event."""
        self._event = threading.Event()

    def wait(self) -> None:
        """Block until the event is notified."""
        self._event.wait()

    def notify(self) -> None:
        """Notify all waiting threads."""
        self._event.set()
