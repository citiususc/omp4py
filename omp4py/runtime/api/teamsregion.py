"""Teams routines of the OpenMP API for the `omp4py` runtime.

The routines read the number of teams and the number of the team of the calling task from its ICVs (`num_teams` and
`team_num`, which are implementation state like the size of the team). Outside of a `teams` region there is one team
and its number is 0.
"""

from __future__ import annotations

import typing

# BEGIN_CYTHON_IMPORTS
from omp4py.runtime.tasks.context import omp_ctx

if typing.TYPE_CHECKING:
    from omp4py.runtime.lowlevel.numeric import pyint

# END_CYTHON_IMPORTS

# BEGIN_CYTHON_IGNORE
__all__ = ["omp_get_num_teams", "omp_get_team_num"]
# END_CYTHON_IGNORE


def omp_get_num_teams() -> pyint:
    """Get the number of teams in the current `teams` region.

    Returns:
        pyint: Number of teams, or 1 if the task is outside of a `teams` region.
    """
    return omp_ctx().icvs.num_teams


def omp_get_team_num() -> pyint:
    """Get the number of the team of the calling thread.

    Returns:
        pyint: Number between 0 and `omp_get_num_teams() - 1`, or 0 if the task is outside of a `teams` region.
    """
    return omp_ctx().icvs.team_num
