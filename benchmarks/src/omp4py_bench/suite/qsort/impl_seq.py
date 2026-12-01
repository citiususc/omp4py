"""Quicksort, sequential. It is the same algorithm as the parallel ones (Lomuto partition, the median of the first, the
middle and the last element as pivot)."""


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


def _quicksort(array, low, high):
    if high > low:
        pi = _partition(array, low, high)
        _quicksort(array, low, pi - 1)
        _quicksort(array, pi + 1, high)


def prepare(inputs: dict) -> dict:
    return {"array": inputs["array"].copy(), "limit": inputs["limit"]}


def run(state: dict):
    array = state["array"]
    _quicksort(array, 0, len(array) - 1)
    return array
