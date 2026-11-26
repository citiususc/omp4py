"""Thread affinity routines of the OpenMP API for the `omp4py` runtime.

The routines report the thread affinity policy and the places that threads are bound to.

The place list is the one that the `OMP_PLACES` environment variable defines: an explicit list of places, with
intervals, or the abstract name `threads`, which has one place for each processor (`threads(n)` for at most `n` of
them). Without `OMP_PLACES` the place list is empty.
"""

from __future__ import annotations

import os
import typing

import cython

# BEGIN_CYTHON_IMPORTS
from omp4py.runtime.icvs import PlacePartition, defaults
from omp4py.runtime.lowlevel.numeric import pyint
from omp4py.runtime.tasks.context import omp_ctx

# END_CYTHON_IMPORTS

__all__ = [
    "omp_get_num_places",
    "omp_get_partition_num_places",
    "omp_get_partition_place_nums",
    "omp_get_place_num",
    "omp_get_place_num_procs",
    "omp_get_place_proc_ids",
    "omp_get_proc_bind",
    "omp_proc_bind_close",
    "omp_proc_bind_false",
    "omp_proc_bind_master",
    "omp_proc_bind_spread",
    "omp_proc_bind_t",
    "omp_proc_bind_true",
]

# BEGIN_CYTHON_IGNORE: conflict with pxd declarations
# Thread affinity policies
type omp_proc_bind_t = pyint  # noqa: PYI042

omp_proc_bind_false: omp_proc_bind_t
omp_proc_bind_true: omp_proc_bind_t
omp_proc_bind_master: omp_proc_bind_t
omp_proc_bind_close: omp_proc_bind_t
omp_proc_bind_spread: omp_proc_bind_t
# END_CYTHON_IGNORE


def _places(partition: PlacePartition | None) -> list[list[int]]:
    """List the processors of each place of a place partition.

    Args:
        partition (PlacePartition | None): Place partition, which is `None` when `OMP_PLACES` is not set.

    Returns:
        list[list[int]]: For each place, the identifiers of its processors.
    """
    if partition is None:
        return []
    if partition.name:
        if partition.name != "threads":  # TODO: `cores`, `sockets`... need the topology of the machine
            return []
        count: int = os.process_cpu_count() or 1
        if len(partition.values) > 0:  # threads(n) asks for n places at most
            count = min(count, partition.values[0])
        return [[proc] for proc in range(count)]
    places: list[list[int]] = []
    start: int = 0
    for i in range(len(partition.partitions)):
        end: int = partition.partitions[i]
        places.append([partition.values[j] for j in range(start, end)])
        start = end
    return places


def omp_get_proc_bind() -> omp_proc_bind_t:
    """Get the thread affinity policy for the next parallel regions that do not have a `proc_bind` clause.

    Returns:
        omp_proc_bind_t: One of `omp_proc_bind_false`, `omp_proc_bind_true`, `omp_proc_bind_master`,
        `omp_proc_bind_close` or `omp_proc_bind_spread`.
    """
    # TODO: when the threads are bound, return the first element of the `bind-var` ICV
    return omp_proc_bind_false


def omp_get_num_places() -> pyint:
    """Get the number of places in the place list.

    The value is the number of places of the `place-partition-var` ICV of the initial task.

    Returns:
        pyint: Number of places, 0 if the place list is empty.
    """
    return len(_places(defaults.implicit_task_vars.place_partition))


def omp_get_place_num_procs(place_num: pyint) -> pyint:
    """Get the number of processors of a place.

    Args:
        place_num (pyint): Number of the place.

    Returns:
        pyint: Number of processors, or 0 if the place does not exist.
    """
    places: list[list[int]] = _places(defaults.implicit_task_vars.place_partition)
    return len(places[place_num]) if 0 <= place_num < len(places) else 0


def omp_get_place_proc_ids(place_num: pyint, ids: typing.Any) -> None:  # noqa: ANN401
    """Get the identifiers of the processors of a place.

    Their meaning is the one that the system gives them: the numbers of the processors.

    Args:
        place_num (pyint): Number of the place. If it does not exist, nothing is done.
        ids (Any): Sequence where the identifiers are written, which can be a list or an array. It must have as
            many elements as `omp_get_place_num_procs(place_num)`.
    """
    places: list[list[int]] = _places(defaults.implicit_task_vars.place_partition)
    if 0 <= place_num < len(places):
        procs: list[int] = places[place_num]
        for i in range(len(procs)):
            ids[i] = procs[i]


def omp_get_place_num() -> pyint:
    """Get the number of the place that the calling thread is bound to.

    Returns:
        pyint: Number of the place, from 0 to `omp_get_num_places() - 1`, or -1 if the thread is not bound to a place.
    """
    # TODO: when the threads are bound, return the place of the thread
    return -1


def omp_get_partition_num_places() -> pyint:
    """Get the number of places in the place partition of the innermost implicit task.

    Returns:
        pyint: Number of places of the `place-partition-var` ICV.
    """
    # TODO: when the threads are bound, the partition of a task is a part of the list
    return len(_places(omp_ctx().icvs.implicit_task_vars.place_partition))


def omp_get_partition_place_nums(place_nums: typing.Any) -> None:  # noqa: ANN401
    """Get the numbers of the places in the place partition of the innermost implicit task.

    Args:
        place_nums (Any): Sequence where the numbers are written, which can be a list or an array. It must have as
            many elements as `omp_get_partition_num_places()`.
    """
    # TODO: when the threads are bound, the partition of a task is a part of the list
    for i in range(omp_get_partition_num_places()):
        place_nums[i] = i


# Initializations
omp_proc_bind_false = 0
omp_proc_bind_true = 1
omp_proc_bind_master = 2
omp_proc_bind_close = 3
omp_proc_bind_spread = 4

if cython.compiled:  # export module global variables
    globals()["omp_proc_bind_t"] = type(omp_proc_bind_false)
    globals()["omp_proc_bind_false"] = omp_proc_bind_false
    globals()["omp_proc_bind_true"] = omp_proc_bind_true
    globals()["omp_proc_bind_master"] = omp_proc_bind_master
    globals()["omp_proc_bind_close"] = omp_proc_bind_close
    globals()["omp_proc_bind_spread"] = omp_proc_bind_spread
