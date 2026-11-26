"""Lock routines of the OpenMP API for the `omp4py` runtime.

A lock is an object that the program creates and initializes with `omp_init_lock` (simple lock) or
`omp_init_nest_lock` (nestable lock) before it uses it. The C API passes the address of the lock variable, which
Python does not have, so the variable is an instance of `omp_lock_t` or `omp_nest_lock_t` that the routines get as
the argument.

The locks are built on the mutexes of the `lowlevel` package. A lock is owned by the thread that sets it.
"""

from __future__ import annotations

import cython

# BEGIN_CYTHON_IMPORTS
from omp4py.runtime.lowlevel.mutex import Mutex, RMutex
from omp4py.runtime.lowlevel.numeric import pyint

# END_CYTHON_IMPORTS

__all__ = [
    "omp_destroy_lock",
    "omp_destroy_nest_lock",
    "omp_init_lock",
    "omp_init_lock_with_hint",
    "omp_init_nest_lock",
    "omp_init_nest_lock_with_hint",
    "omp_lock_hint_contended",
    "omp_lock_hint_none",
    "omp_lock_hint_nonspeculative",
    "omp_lock_hint_speculative",
    "omp_lock_hint_t",
    "omp_lock_hint_uncontended",
    "omp_lock_t",
    "omp_nest_lock_t",
    "omp_set_lock",
    "omp_set_nest_lock",
    "omp_test_lock",
    "omp_test_nest_lock",
    "omp_unset_lock",
    "omp_unset_nest_lock",
]

# BEGIN_CYTHON_IGNORE: conflict with pxd declarations
# Lock hints
type omp_lock_hint_t = pyint  # noqa: PYI042

omp_lock_hint_none: omp_lock_hint_t
omp_lock_hint_uncontended: omp_lock_hint_t
omp_lock_hint_contended: omp_lock_hint_t
omp_lock_hint_nonspeculative: omp_lock_hint_t
omp_lock_hint_speculative: omp_lock_hint_t
# END_CYTHON_IGNORE


_NOT_INITIALIZED = "the lock is not initialized"
_NOT_SET = "the lock is not set"
_NOT_OWNED = "the lock is not owned by the calling thread"


class omp_lock_t:  # noqa: N801
    """Simple lock.

    The lock is uninitialized when it is created. It has to be initialized with `omp_init_lock` or
    `omp_init_lock_with_hint` before it is used, and it can be made uninitialized again with `omp_destroy_lock`.

    Attributes:
        _mutex (Mutex | None): The mutex of the lock, or `None` while the lock is uninitialized.
    """

    _mutex: Mutex | None

    def __init__(self) -> None:
        """Create an uninitialized lock."""
        self._mutex = None


class omp_nest_lock_t:  # noqa: N801
    """Nestable lock.

    The lock is uninitialized when it is created. It has to be initialized with `omp_init_nest_lock` or
    `omp_init_nest_lock_with_hint` before it is used, and it can be made uninitialized again with
    `omp_destroy_nest_lock`.

    Attributes:
        _mutex (RMutex | None): The mutex of the lock, or `None` while the lock is uninitialized.
    """

    _mutex: RMutex | None

    def __init__(self) -> None:
        """Create an uninitialized lock."""
        self._mutex = None


def omp_init_lock(lock: omp_lock_t) -> None:
    """Initialize a simple lock to the unlocked state.

    Args:
        lock (omp_lock_t): Lock to initialize. It has to be uninitialized.
    """
    lock._mutex = Mutex.new()  # noqa: SLF001


def omp_init_nest_lock(lock: omp_nest_lock_t) -> None:
    """Initialize a nestable lock to the unlocked state, with the nesting count at zero.

    Args:
        lock (omp_nest_lock_t): Lock to initialize. It has to be uninitialized.
    """
    lock._mutex = RMutex.new()  # noqa: SLF001


def omp_init_lock_with_hint(lock: omp_lock_t, hint: omp_lock_hint_t) -> None:
    """Initialize a simple lock to the unlocked state, with a hint about how it is going to be used.

    The hint is ignored, which the standard allows.

    Args:
        lock (omp_lock_t): Lock to initialize. It has to be uninitialized.
        hint (omp_lock_hint_t): One of the `omp_lock_hint_*` constants.
    """
    lock._mutex = Mutex.new()  # noqa: SLF001


def omp_init_nest_lock_with_hint(lock: omp_nest_lock_t, hint: omp_lock_hint_t) -> None:
    """Initialize a nestable lock to the unlocked state, with a hint about how it is going to be used.

    The hint is ignored, which the standard allows.

    Args:
        lock (omp_nest_lock_t): Lock to initialize. It has to be uninitialized.
        hint (omp_lock_hint_t): One of the `omp_lock_hint_*` constants.
    """
    lock._mutex = RMutex.new()  # noqa: SLF001


def omp_destroy_lock(lock: omp_lock_t) -> None:
    """Make a simple lock uninitialized.

    Args:
        lock (omp_lock_t): Lock to destroy. It has to be unlocked.
    """
    lock._mutex = None  # noqa: SLF001


def omp_destroy_nest_lock(lock: omp_nest_lock_t) -> None:
    """Make a nestable lock uninitialized.

    Args:
        lock (omp_nest_lock_t): Lock to destroy. It has to be unlocked.
    """
    lock._mutex = None  # noqa: SLF001


def omp_set_lock(lock: omp_lock_t) -> None:
    """Set a simple lock, waiting until it is available.

    A thread that sets a lock that it already owns waits for ever.

    Args:
        lock (omp_lock_t): Lock to set.

    Raises:
        RuntimeError: If the lock is not initialized.
    """
    if lock._mutex is None:  # noqa: SLF001
        raise RuntimeError(_NOT_INITIALIZED)
    lock._mutex.lock()  # noqa: SLF001


def omp_set_nest_lock(lock: omp_nest_lock_t) -> None:
    """Set a nestable lock, waiting until it is available.

    The lock is available if nobody owns it or if the calling thread already does, in which case the nesting count
    grows.

    Args:
        lock (omp_nest_lock_t): Lock to set.

    Raises:
        RuntimeError: If the lock is not initialized.
    """
    if lock._mutex is None:  # noqa: SLF001
        raise RuntimeError(_NOT_INITIALIZED)
    lock._mutex.lock()  # noqa: SLF001


def omp_unset_lock(lock: omp_lock_t) -> None:
    """Unset a simple lock, which has to be set.

    Args:
        lock (omp_lock_t): Lock to unset.

    Raises:
        RuntimeError: If the lock is not initialized or it is not set.
    """
    if lock._mutex is None:  # noqa: SLF001
        raise RuntimeError(_NOT_INITIALIZED)
    if not lock._mutex.locked():  # noqa: SLF001
        raise RuntimeError(_NOT_SET)
    lock._mutex.unlock()  # noqa: SLF001


def omp_unset_nest_lock(lock: omp_nest_lock_t) -> None:
    """Unset a nestable lock that the calling thread owns.

    It decrements the nesting count, and the lock becomes available when the count gets to zero.

    Args:
        lock (omp_nest_lock_t): Lock to unset.

    Raises:
        RuntimeError: If the lock is not initialized or the calling thread does not own it.
    """
    if lock._mutex is None:  # noqa: SLF001
        raise RuntimeError(_NOT_INITIALIZED)
    if not lock._mutex.owned():  # noqa: SLF001
        raise RuntimeError(_NOT_OWNED)
    lock._mutex.unlock()  # noqa: SLF001


def omp_test_lock(lock: omp_lock_t) -> bool:
    """Try to set a simple lock without waiting.

    Args:
        lock (omp_lock_t): Lock to set.

    Returns:
        bool: `True` if the lock was set, `False` if it is not available.

    Raises:
        RuntimeError: If the lock is not initialized.
    """
    if lock._mutex is None:  # noqa: SLF001
        raise RuntimeError(_NOT_INITIALIZED)
    return lock._mutex.test()  # noqa: SLF001


def omp_test_nest_lock(lock: omp_nest_lock_t) -> pyint:
    """Try to set a nestable lock without waiting.

    Args:
        lock (omp_nest_lock_t): Lock to set.

    Returns:
        pyint: The nesting count after setting the lock, or 0 if it is not available.

    Raises:
        RuntimeError: If the lock is not initialized.
    """
    if lock._mutex is None:  # noqa: SLF001
        raise RuntimeError(_NOT_INITIALIZED)
    return lock._mutex.level() if lock._mutex.test() else 0  # noqa: SLF001


# Initializations
omp_lock_hint_none = 0
omp_lock_hint_uncontended = 1
omp_lock_hint_contended = 2
omp_lock_hint_nonspeculative = 4
omp_lock_hint_speculative = 8

if cython.compiled:  # export module global variables
    globals()["omp_lock_hint_t"] = type(omp_lock_hint_none)
    globals()["omp_lock_hint_none"] = omp_lock_hint_none
    globals()["omp_lock_hint_uncontended"] = omp_lock_hint_uncontended
    globals()["omp_lock_hint_contended"] = omp_lock_hint_contended
    globals()["omp_lock_hint_nonspeculative"] = omp_lock_hint_nonspeculative
    globals()["omp_lock_hint_speculative"] = omp_lock_hint_speculative
