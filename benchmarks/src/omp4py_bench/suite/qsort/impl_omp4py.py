"""Quicksort with OMP4Py, without types.

A subarray with more than `limit` elements sorts its two halves in two tasks; a smaller one is sorted by plain
recursion in the thread that has it (`_sort`). The tasks are only where there is work to share: below the limit a
`task if(false)` would still create and run a task for every call, which costs more than the sort of a small array.
"""

from omp4py import omp

from omp4py_bench.core.options import compile_enabled


@omp(compile=compile_enabled())
def _partition(array, low, high):
    mid = low + (high - low) // 2
    if array[mid] < array[low]:
        array[mid], array[low] = array[low], array[mid]
    if array[high] < array[low]:
        array[high], array[low] = array[low], array[high]
    if array[mid] < array[high]:  # the median of the three goes to the end, where the partition takes its pivot
        array[mid], array[high] = array[high], array[mid]
    pivot = array[high]
    i = low - 1
    for j in range(low, high):
        if array[j] <= pivot:
            i += 1
            array[i], array[j] = array[j], array[i]
    array[i + 1], array[high] = array[high], array[i + 1]
    return i + 1


@omp(compile=compile_enabled())
def _sort(array, low, high):
    if high > low:
        pi = _partition(array, low, high)
        _sort(array, low, pi - 1)
        _sort(array, pi + 1, high)


@omp(compile=compile_enabled())
def _quicksort(array, low, high, limit):
    if high > low:
        pi = _partition(array, low, high)

        if high - low > limit:
            with omp("task"):
                _quicksort(array, low, pi - 1, limit)

            with omp("task"):
                _quicksort(array, pi + 1, high, limit)
        else:
            _sort(array, low, pi - 1)
            _sort(array, pi + 1, high)


@omp(compile=compile_enabled())
def _qsort(array, limit):
    with omp("parallel"):
        with omp("single"):
            _quicksort(array, 0, len(array) - 1, limit)


def prepare(inputs: dict) -> dict:
    return {"array": inputs["array"].copy(), "limit": inputs["limit"]}


def run(state: dict):
    _qsort(state["array"], state["limit"])
    return state["array"]
