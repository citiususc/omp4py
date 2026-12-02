"""Word count with PyOMP (Numba): list of strings, `str.split` and typed dictionaries in nopython mode."""

from numba.openmp import njit
from numba.openmp import openmp_context as openmp


@njit
def _wordcount(lines):
    count = {}
    with openmp("parallel"):
        local_count = {}
        with openmp("for"):
            for i in range(len(lines)):
                for word in lines[i].split():
                    if word in local_count:
                        local_count[word] += 1
                    else:
                        local_count[word] = 1

        with openmp("critical"):
            for word in local_count:
                if word in count:
                    count[word] += local_count[word]
                else:
                    count[word] = local_count[word]
    return count


def run(state: dict) -> dict:
    return dict(_wordcount(state["lines"]))
