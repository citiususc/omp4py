"""Timing routines of the OpenMP API for the `omp4py` runtime.

The routines give a portable wall clock timer. The clock is the monotonic one of the operating system, which the
`lowlevel.clock` module reads in C when the runtime is compiled.
"""

from __future__ import annotations

import typing

# BEGIN_CYTHON_IMPORTS
from omp4py.runtime.lowlevel.clock import wtick, wtime

if typing.TYPE_CHECKING:
    from omp4py.runtime.lowlevel.numeric import pyfloat

# END_CYTHON_IMPORTS

# BEGIN_CYTHON_IGNORE
__all__ = ["omp_get_wtick", "omp_get_wtime"]
# END_CYTHON_IGNORE


def omp_get_wtime() -> pyfloat:
    """Get the elapsed wall clock time in seconds.

    The value is the time since some moment in the past. That moment is arbitrary, but it does not change while the
    program runs, so the difference between two calls is the time that passed between them.

    Returns:
        pyfloat: Seconds since that moment.
    """
    return wtime()


def omp_get_wtick() -> pyfloat:
    """Get the precision of the timer that `omp_get_wtime` uses.

    Returns:
        pyfloat: Seconds between two successive clock ticks.
    """
    return wtick()
