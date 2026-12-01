"""FFT with PyOMP (Numba).

Every transform is ONE parallel region (a region of PyOMP costs about a microsecond): the stages are a loop in it, every
stage is a worksharing `for` over the `n / 2` butterflies, and the barrier at the end of the `for` is the only
synchronization between stages. The two arrays change roles at every stage, which each thread does with its own two
names.

The other implementations do the stages two by two (radix 4) and all the transforms in one region. Numba's OpenMP
translator ends the process with a segmentation fault when it compiles that form (the compiler, not the program, dies),
so PyOMP has the radix-2 one; the result is the same, bit by bit.
"""

import numpy as np
from numba.openmp import njit
from numba.openmp import openmp_context as openmp


@njit
def _transform(n, ln2, x, y, w, sgn, scale):
    half = n // 2
    with openmp("parallel"):
        src = x
        dst = y
        in_x = True
        for s in range(ln2):
            if s == ln2 - 1 and not in_x:  # the last stage reads x
                with openmp("for"):
                    for i in range(2 * n):
                        x[i] = y[i]
                src = x
                dst = y
                in_x = True
            with openmp("for"):
                for t in range(half):
                    k = t & ((1 << s) - 1)
                    jw = t - k
                    wr = w[jw * 2]
                    wi = w[jw * 2 + 1]
                    if sgn < 0.0:
                        wi = -wi
                    ia = t * 2
                    ib = n + ia
                    ic = (2 * jw + k) * 2
                    idd = (2 << s) + ic
                    c0 = (src[ia] + src[ib]) * scale
                    c1 = (src[ia + 1] + src[ib + 1]) * scale
                    ambr = (src[ia] - src[ib]) * scale
                    ambu = (src[ia + 1] - src[ib + 1]) * scale
                    dst[ic] = c0
                    dst[ic + 1] = c1
                    dst[idd] = wr * ambr - wi * ambu
                    dst[idd + 1] = wi * ambr + wr * ambu
            tmp = src
            src = dst
            dst = tmp
            in_x = not in_x


def prepare(inputs: dict) -> dict:
    return {**inputs, "x": inputs["x"].copy(), "y": np.empty(2 * inputs["n"])}


def run(state: dict) -> np.ndarray:
    n, ln2, x, y, w = state["n"], state["ln2"], state["x"], state["y"], state["w"]
    for _ in range(state["reps"]):
        _transform(n, ln2, x, y, w, 1.0, 1.0)
        _transform(n, ln2, y, x, w, -1.0, 0.5)
    _transform(n, ln2, x, y, w, 1.0, 1.0)
    return y
