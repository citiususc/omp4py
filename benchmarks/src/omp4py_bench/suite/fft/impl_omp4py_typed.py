"""FFT with OMP4Py and types: `double` memoryviews and C integers.

All the transforms (`2 * reps + 1`, forward and back) are inside ONE parallel region, and the stages are done two by
two: a radix-4 pass reads four values and writes four, which is half the passes over the memory of the radix-2
butterflies (the FFT is limited by the memory bandwidth, not by the arithmetic). Every pass is a worksharing `for`, and
the barrier at its end is the only synchronization. The arithmetic is exactly that of two radix-2 stages one after the
other, so the result is the same, bit by bit. With an odd number of stages the last one is a radix-2 pass.
"""

import cython
import numpy as np
from omp4py import omp

from omp4py_bench.core.options import CYTHON, TYPED, compile_enabled


@omp(compile=compile_enabled(), **CYTHON, compiler_args=TYPED)
def _fft(n: cython.int, ln2: cython.int, reps: cython.int, x2, y2, w2):
    x: cython.double[:] = x2
    y: cython.double[:] = y2
    w: cython.double[:] = w2
    q: cython.int = n // 4
    h: cython.int = n // 2
    with omp("parallel"):
        for r in range(2 * reps + 1):
            sgn: cython.double = 1.0
            scale: cython.double = 1.0
            if r % 2 == 1:
                sgn = -1.0
                scale = 0.5
            src: cython.double[:] = x if r % 2 == 0 else y
            dst: cython.double[:] = y if r % 2 == 0 else x
            target: cython.double[:] = dst
            npass: cython.int = 0
            s: cython.int = 0
            while s + 1 < ln2:
                mj: cython.int = 1 << s
                with omp("for"):
                    for t in range(q):
                        k: cython.int = t & (mj - 1)
                        jw: cython.int = t - k
                        w1r: cython.double = w[2 * jw]
                        w1i: cython.double = w[2 * jw + 1]
                        w2r: cython.double = w[2 * (jw + q)]
                        w2i: cython.double = w[2 * (jw + q) + 1]
                        w3r: cython.double = w[4 * jw]
                        w3i: cython.double = w[4 * jw + 1]
                        if sgn < 0.0:
                            w1i = -w1i
                            w2i = -w2i
                            w3i = -w3i
                        i1: cython.int = 2 * t
                        i2: cython.int = i1 + 2 * q
                        i3: cython.int = i2 + 2 * q
                        i4: cython.int = i3 + 2 * q
                        ar: cython.double = (src[i1] + src[i3]) * scale
                        ai: cython.double = (src[i1 + 1] + src[i3 + 1]) * scale
                        br: cython.double = (src[i2] + src[i4]) * scale
                        bi: cython.double = (src[i2 + 1] + src[i4 + 1]) * scale
                        cr: cython.double = (src[i1] - src[i3]) * scale
                        ci: cython.double = (src[i1 + 1] - src[i3 + 1]) * scale
                        dr: cython.double = (src[i2] - src[i4]) * scale
                        di: cython.double = (src[i2 + 1] - src[i4 + 1]) * scale
                        c2r: cython.double = w1r * cr - w1i * ci
                        c2i: cython.double = w1i * cr + w1r * ci
                        d2r: cython.double = w2r * dr - w2i * di
                        d2i: cython.double = w2i * dr + w2r * di
                        o1: cython.int = 2 * (4 * jw + k)
                        o3: cython.int = o1 + 2 * mj
                        o2: cython.int = o3 + 2 * mj
                        o4: cython.int = o2 + 2 * mj
                        dst[o1] = (ar + br) * scale
                        dst[o1 + 1] = (ai + bi) * scale
                        dst[o3] = (c2r + d2r) * scale
                        dst[o3 + 1] = (c2i + d2i) * scale
                        er: cython.double = (ar - br) * scale
                        ei: cython.double = (ai - bi) * scale
                        fr: cython.double = (c2r - d2r) * scale
                        fi: cython.double = (c2i - d2i) * scale
                        dst[o2] = w3r * er - w3i * ei
                        dst[o2 + 1] = w3i * er + w3r * ei
                        dst[o4] = w3r * fr - w3i * fi
                        dst[o4 + 1] = w3i * fr + w3r * fi
                tmp: cython.double[:] = src
                src = dst
                dst = tmp
                npass += 1
                s += 2
            if s < ln2:
                with omp("for"):
                    for t in range(h):
                        k: cython.int = t & ((1 << s) - 1)
                        jw: cython.int = t - k
                        wr: cython.double = w[2 * jw]
                        wi: cython.double = w[2 * jw + 1]
                        if sgn < 0.0:
                            wi = -wi
                        ia: cython.int = 2 * t
                        ib: cython.int = n + ia
                        ic: cython.int = (2 * jw + k) * 2
                        idd: cython.int = (2 << s) + ic
                        c0: cython.double = (src[ia] + src[ib]) * scale
                        c1: cython.double = (src[ia + 1] + src[ib + 1]) * scale
                        ambr: cython.double = (src[ia] - src[ib]) * scale
                        ambu: cython.double = (src[ia + 1] - src[ib + 1]) * scale
                        dst[ic] = c0
                        dst[ic + 1] = c1
                        dst[idd] = wr * ambr - wi * ambu
                        dst[idd + 1] = wi * ambr + wr * ambu
                tmp = src
                src = dst
                dst = tmp
                npass += 1
            if npass % 2 == 0:  # the result is in the source array, and the next transform needs it in the other one
                with omp("for"):
                    for i in range(2 * n):
                        target[i] = src[i]


def prepare(inputs: dict) -> dict:
    return {**inputs, "x": inputs["x"].copy(), "y": np.empty(2 * inputs["n"])}


def run(state: dict) -> np.ndarray:
    _fft(state["n"], state["ln2"], state["reps"], state["x"], state["y"], state["w"])
    return state["y"]
