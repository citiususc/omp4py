"""FFT, sequential reference in plain Python. It works on lists, which are faster than numpy arrays for scalar
access."""

import numpy as np

from omp4py_bench.suite.fft._common import roundtrips


def _step(n, mj, a, c, w, sgn, scale):
    # a: source, whose second half starts at n; c: target, whose second half starts at 2 * mj
    mj2 = 2 * mj
    for j in range(n // mj2):
        jw = j * mj
        jc = j * mj2
        wr = w[jw * 2]
        wi = w[jw * 2 + 1]
        if sgn < 0.0:
            wi = -wi
        for k in range(mj):
            ia = (jw + k) * 2
            ib = n + ia
            ic = (jc + k) * 2
            idd = mj2 + ic
            c[ic] = (a[ia] + a[ib]) * scale
            c[ic + 1] = (a[ia + 1] + a[ib + 1]) * scale
            ambr = (a[ia] - a[ib]) * scale
            ambu = (a[ia + 1] - a[ib + 1]) * scale
            c[idd] = wr * ambr - wi * ambu
            c[idd + 1] = wi * ambr + wr * ambu


def prepare(inputs: dict) -> dict:
    return {**inputs, "x": inputs["x"].tolist(), "y": [0.0] * (2 * inputs["n"]), "w": inputs["w"].tolist()}


def run(state: dict) -> np.ndarray:
    roundtrips(state["n"], state["ln2"], state["reps"], state["x"], state["y"], state["w"], _step)
    return np.array(state["y"])
