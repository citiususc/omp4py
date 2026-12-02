"""Wall clock of the `omp4py` runtime.

This module gives the time that the `omp_get_wtime` and `omp_get_wtick` routines return.

In pure Python mode it uses `time.perf_counter`. In the compiled runtime the `.pxd` file defines the same two
functions in C, with the monotonic clock of the operating system (`QueryPerformanceCounter` in Windows and
`clock_gettime` in the other systems). They return a C `double` and need no Python object, so they cost one system
call and nothing more, and they have no Python code in them.
"""

from __future__ import annotations

import time
import typing

if typing.TYPE_CHECKING:
    from omp4py.runtime.lowlevel.numeric import pyfloat

# BEGIN_CYTHON_IGNORE
__all__ = ["wtick", "wtime"]


def wtime() -> pyfloat:
    """Get the elapsed wall clock time in seconds, from some moment in the past that does not change.

    Returns:
        pyfloat: Seconds since that moment.
    """
    return time.perf_counter()


def wtick() -> pyfloat:
    """Get the precision of the clock of `wtime`.

    Returns:
        pyfloat: Seconds between two ticks of the clock.
    """
    return time.get_clock_info("perf_counter").resolution


# END_CYTHON_IGNORE
