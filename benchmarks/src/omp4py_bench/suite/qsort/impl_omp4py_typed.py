"""Quicksort with OMP4Py and types: the array is a memoryview of doubles.

A subarray with more than `limit` elements sorts its two halves in two tasks. A smaller one is sorted by `_sort`, in
the thread that has it, and `_sort` is **iterative**: one function with an explicit stack and no calls.

That is the part that matters. In compiled code, passing a memoryview to a function counts a reference on the object
that owns it, and all the threads share that object: a recursive sort, one call for each small piece, made every thread
update the same counter. Sorting the same pieces with the recursive function was 3.6 times slower with one thread, and
the time did not go down with more than four threads; the iterative `_sort` touches the memoryview once for each piece
and scales to the cores. (The same happens to any compiled function that a parallel loop calls many times with an
array.)

`_partition` is called once for each task, a few hundred times in all, so it is a `cython.ccall`: a C function. `@omp`
has to be the innermost decorator.
"""

import cython
from omp4py import omp

from omp4py_bench.core.options import CYTHON, TYPED, compile_enabled


@cython.ccall
@cython.exceptval(check=False)
@omp(compile=compile_enabled(), **CYTHON, compiler_args=TYPED)
def _partition(array: cython.double[:], low: cython.longlong, high: cython.longlong) -> cython.longlong:
    mid: cython.longlong = low + (high - low) // 2
    if array[mid] < array[low]:
        array[mid], array[low] = array[low], array[mid]
    if array[high] < array[low]:
        array[high], array[low] = array[low], array[high]
    if array[mid] < array[high]:  # the median of the three goes to the end, where the partition takes its pivot
        array[mid], array[high] = array[high], array[mid]
    pivot: cython.double = array[high]
    i: cython.longlong = low - 1
    j: cython.longlong
    for j in range(low, high):
        if array[j] <= pivot:
            i += 1
            array[i], array[j] = array[j], array[i]
    array[i + 1], array[high] = array[high], array[i + 1]
    return i + 1


@omp(compile=compile_enabled(), **CYTHON, compiler_args=TYPED)
def _sort(array: cython.double[:], first: cython.longlong, last: cython.longlong):
    stack = cython.declare(cython.longlong[128])  # pairs (low, high) of the parts that are left
    top: cython.int = 2
    stack[0] = first
    stack[1] = last
    low: cython.longlong
    high: cython.longlong
    mid: cython.longlong
    i: cython.longlong
    j: cython.longlong
    pivot: cython.double
    while top > 0:
        top -= 2
        low = stack[top]
        high = stack[top + 1]
        if high <= low:
            continue
        mid = low + (high - low) // 2
        if array[mid] < array[low]:
            array[mid], array[low] = array[low], array[mid]
        if array[high] < array[low]:
            array[high], array[low] = array[low], array[high]
        if array[mid] < array[high]:
            array[mid], array[high] = array[high], array[mid]
        pivot = array[high]
        i = low - 1
        for j in range(low, high):
            if array[j] <= pivot:
                i += 1
                array[i], array[j] = array[j], array[i]
        array[i + 1], array[high] = array[high], array[i + 1]
        # the larger part goes first, so it is the last one to be taken and the stack has log2(n) levels at most
        if i + 1 - low > high - (i + 1):
            stack[top] = low
            stack[top + 1] = i
            stack[top + 2] = i + 2
            stack[top + 3] = high
        else:
            stack[top] = i + 2
            stack[top + 1] = high
            stack[top + 2] = low
            stack[top + 3] = i
        top += 4


@omp(compile=compile_enabled(), **CYTHON, compiler_args=TYPED)
def _quicksort(array: cython.double[:], low: cython.longlong, high: cython.longlong, limit: cython.longlong):
    if high > low:
        pi: cython.longlong = _partition(array, low, high)

        if high - low > limit:
            with omp("task"):
                _quicksort(array, low, pi - 1, limit)

            with omp("task"):
                _quicksort(array, pi + 1, high, limit)
        else:
            _sort(array, low, pi - 1)
            _sort(array, pi + 1, high)


@omp(compile=compile_enabled(), **CYTHON, compiler_args=TYPED)
def _qsort(array: cython.double[:], limit: cython.longlong):
    with omp("parallel"):
        with omp("single"):
            _quicksort(array, 0, array.shape[0] - 1, limit)


def prepare(inputs: dict) -> dict:
    return {"array": inputs["array"].copy(), "limit": inputs["limit"]}


def run(state: dict):
    _qsort(state["array"], state["limit"])
    return state["array"]
