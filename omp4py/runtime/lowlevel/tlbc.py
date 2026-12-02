"""Thread-local bytecode of the calling thread, in the free-threaded builds of CPython 3.14 and 3.15.

In those builds every thread runs its own copy of the (specialized) bytecode of a function, except the main thread: it
runs the original bytecode, which is stored inside the code object itself. When the main thread and another thread run
the same recursive function at the same time, the other thread runs about 1.7 times slower. A parallel region has the
main thread running code that its other threads run too, so it makes the main thread use a copy of its own.

Three functions give that, and they are **only in the compiled runtime** (`tlbc.pxd`, in C, with the internal
definition of the thread state of CPython, for any 3.14 or 3.15 free-threaded build):

- `tlbc_get` gives the index of the copy that the calling thread uses (0 is the original, the main thread's).
- `tlbc_set` changes it. The functions that are running keep their copy.
- `tlbc_master` gives the index for the main thread: the first call creates a thread state that no thread runs, which
  holds the index (CPython only keeps the copies of the indices of live thread states).

In pure Python mode there is no way to do it safely, so the functions do nothing and give -1, the same as the
compiled ones in the interpreters that have no copies of the bytecode (the GIL builds and the versions before 3.14 or
after 3.15).
"""

from __future__ import annotations

import typing

if typing.TYPE_CHECKING:
    from omp4py.runtime.lowlevel.numeric import pyint

# BEGIN_CYTHON_IGNORE
__all__ = ["tlbc_get", "tlbc_master", "tlbc_set"]


def tlbc_get() -> pyint:
    """Give the index of the copy of the bytecode that the calling thread runs.

    Returns:
        pyint: -1 always: in pure Python mode there is no access to the thread-local bytecode.
    """
    return -1


def tlbc_set(index: pyint) -> None:
    """Change the copy of the bytecode that the calling thread runs. In pure Python mode it does nothing.

    Args:
        index (pyint): Index of the copy (0 is the original).
    """


def tlbc_master() -> pyint:
    """Give the index of the copy of the bytecode that the main thread uses in a parallel region.

    Returns:
        pyint: -1 always: in pure Python mode there is no copy of the bytecode for the main thread.
    """
    return -1


# END_CYTHON_IGNORE

