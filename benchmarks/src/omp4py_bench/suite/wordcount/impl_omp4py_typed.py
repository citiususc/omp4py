"""Word count with OMP4Py and types.

There is little to type in a program made of strings and dictionaries: the annotations give C integers to the loop
index and to the counts, and say that the dictionaries and the words are a `dict` and a `str`, so Cython calls the
dictionary functions of the C API directly instead of looking the methods up. The variables of each thread (the local
dictionary, the word) are declared inside the region, so they are private.
"""

import cython
from omp4py import omp

from omp4py_bench.core.options import CYTHON, TYPED, compile_enabled


@omp(compile=compile_enabled(), **CYTHON, compiler_args=TYPED)
def _wordcount(lines: list):
    count: dict = {}
    n_lines: cython.int = len(lines)
    with omp("parallel"):
        local_count: dict = {}
        with omp("for"):
            for i in range(n_lines):
                line: str = lines[i]
                for word in line.split():
                    if word in local_count:
                        local_count[word] += 1
                    else:
                        local_count[word] = 1

        with omp("critical"):
            for word, n in local_count.items():
                if word in count:
                    count[word] += n
                else:
                    count[word] = n
    return count


def run(state: dict) -> dict:
    return _wordcount(state["lines"])
