"""Task routines of the OpenMP API for the `omp4py` runtime."""

from __future__ import annotations

import typing

# BEGIN_CYTHON_IMPORTS
from omp4py.runtime.tasks.context import omp_ctx

if typing.TYPE_CHECKING:
    from omp4py.runtime.lowlevel.numeric import pyint

# END_CYTHON_IMPORTS

# BEGIN_CYTHON_IGNORE
__all__ = ["omp_get_max_task_priority", "omp_in_final"]
# END_CYTHON_IGNORE


def omp_in_final() -> bool:
    """Tell whether the code that calls it is in a final task region.

    Returns:
        bool: `True` if the current task is a final task, that is, it was created with a `final` clause whose
        expression was true or its parent is final.
    """
    return omp_ctx().task.is_final


def omp_get_max_task_priority() -> pyint:
    """Get the maximum value that can be specified in the `priority` clause of a `task` construct.

    Returns:
        pyint: Value of the `max-task-priority-var` ICV.
    """
    return omp_ctx().icvs.global_vars.max_task_priority
