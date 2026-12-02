"""Word count with OMP4Py, without types.

`local_count` is created inside the `parallel` region, so every thread has its own dictionary. The `critical` block
joins it into the shared one, one thread at a time. The counts are added: `dict.update` (as the old version did) would
replace the count of a word that two threads have in common and lose words.
"""

from omp4py import omp

from omp4py_bench.core.options import compile_enabled


@omp(compile=compile_enabled())
def _wordcount(lines):
    count = {}
    with omp("parallel"):
        local_count = {}
        with omp("for"):
            for i in range(len(lines)):
                for word in lines[i].split():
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
