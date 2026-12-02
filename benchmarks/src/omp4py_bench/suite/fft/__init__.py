"""FFT: Stockham transform of a complex vector, forward and back, with a parallel loop in every pass over the data.

The parallel implementations do all the transforms in one `parallel` region, with a worksharing `for` per pass (two
stages at a time, radix 4). The vector is transformed `reps` times forward and back (the inverse is scaled in the
butterflies, so the data does not grow), and once more forward to get the spectrum that is checked against numpy.
The FFT is limited by the memory bandwidth, so the biggest classes scale less than the arithmetic would allow.
"""

from __future__ import annotations

import functools
import math
from typing import Any

import numpy as np

from omp4py_bench.core.benchmark import Benchmark, close

# ln2: log2 of the number of complex values. reps: forward + back round trips. Every class is about four times the work.
_CLASSES = {
    "S": {"ln2": 12, "reps": 1, "seed": 331},
    "W": {"ln2": 18, "reps": 23, "seed": 331},
    "A": {"ln2": 20, "reps": 20, "seed": 331},
    "B": {"ln2": 22, "reps": 18, "seed": 331},
    "C": {"ln2": 24, "reps": 17, "seed": 331},
}


@functools.lru_cache(maxsize=1)
def _data(ln2: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """The input vector and the table of twiddle factors; complex numbers are pairs of doubles (re, im)."""
    n = 1 << ln2
    x = np.random.default_rng(seed).random(2 * n)
    angle = (2.0 * math.pi / n) * np.arange(n // 2)
    w = np.empty(n)
    w[0::2] = np.cos(angle)
    w[1::2] = np.sin(angle)
    return x, w


def _make_inputs(params: dict[str, Any]) -> dict[str, Any]:
    x, w = _data(params["ln2"], params["seed"])
    return {"n": 1 << params["ln2"], "ln2": params["ln2"], "reps": params["reps"], "x": x, "w": w}


def _spectrum(result: Any) -> np.ndarray:
    y = np.asarray(result)
    return y[0::2] + 1j * y[1::2]


def _check(result: Any, params: dict[str, Any]) -> str | None:
    x, _ = _data(params["ln2"], params["seed"])
    n = 1 << params["ln2"]
    # the forward transform uses the factors exp(+i...), so it is n times the inverse transform of numpy
    expected = n * np.fft.ifft(x[0::2] + 1j * x[1::2])
    error = float(np.linalg.norm(_spectrum(result) - expected) / np.linalg.norm(expected))
    return None if error < 1e-8 else f"the spectrum is {error:.1e} (relative) away from the one of numpy"


def _summarize(result: Any) -> tuple[float, float, float]:
    y = np.asarray(result)
    return float(y[0::2].sum()), float(y[1::2].sum()), float(np.dot(y, y))


def _same(a: Any, b: Any) -> bool:
    return all(close(p, q, 1e-9) for p, q in zip(a, b, strict=True))


BENCHMARK = Benchmark(
    name="fft",
    title="FFT",
    description="Fast Fourier transform of a vector of complex numbers, forward and back: a parallel loop per pass over the data.",
    directives=("parallel", "for"),
    classes=_CLASSES,
    meanings={"ln2": "log2 of the vector size", "reps": "forward and back transforms", "seed": "random seed"},
    work=lambda params: (1 << params["ln2"]) * params["ln2"] * (2 * params["reps"] + 1),
    make_inputs=_make_inputs,
    check=_check,
    summarize=_summarize,
    same=_same,
    show=lambda result: f"|X|^2 = {_summarize(result)[2]:.6e}",
)
