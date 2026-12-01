"""The process that runs one implementation of a benchmark: `python -m omp4py_bench.core.worker`.

The runner starts one of these for every implementation, so a crash of a backend (PyOMP aborts the process when it does
not support a clause), a hang or the memory of a compilation do not touch the other implementations. The job comes in
JSON through the standard input; the progress goes to the standard output and the last line is `@@RESULT@@` and the
result in JSON.
"""

from __future__ import annotations

import json
import sys
import time
from typing import Any

from omp4py_bench import suite
from omp4py_bench.core.backends import BACKENDS, load_module

MARK = "@@RESULT@@"


def normalize(value: Any) -> Any:
    """Make a result that went through JSON comparable with one that did not: the lists are tuples again."""
    if isinstance(value, list):
        return tuple(normalize(v) for v in value)
    return value


def _once(module: Any, inputs: Any) -> tuple[float, Any]:
    prepare = getattr(module, "prepare", None)
    state = inputs if prepare is None else prepare(inputs)
    start = time.perf_counter()
    result = module.run(state)
    return time.perf_counter() - start, result


def _problem(message: Exception) -> str:
    lines = str(message).strip().splitlines()
    return f"{type(message).__name__}: {lines[-1][:160] if lines else ''}"


def work(job: dict[str, Any]) -> dict[str, Any]:  # noqa: C901, PLR0912
    """Do a job: check the implementation, time it and compare its results.

    Args:
        job: `benchmark`, `backend`, `params`, `threads`, `repeats`, `verify`, `compile` and `reference` (the result of
            another implementation of the same inputs, or `None`).

    Returns: `status`, `reason`, `note`, `verified`, `measures` (threads, times, value, error) and `first` (the first
    result).
    """
    bench = suite.get(job["benchmark"])
    backend = BACKENDS[job["backend"]]
    out: dict[str, Any] = {"status": "ok", "reason": "", "note": "", "verified": None, "measures": [], "first": None}
    if not backend.check(job["compile"]):
        return {**out, "status": "unavailable", "reason": backend.reason}
    out["note"] = backend.note
    try:
        module = load_module(bench.module, backend.key)
    except Exception as error:  # noqa: BLE001  (a compilation error is a result, not a crash)
        return {**out, "status": "failed", "reason": _problem(error)}
    if module is None:
        return {**out, "status": "unsupported", "reason": "there is no implementation"}

    threads = job["threads"]
    small = bench.parameters("S")
    small_inputs = bench.make_inputs(small)
    try:
        backend.set_threads(min(2, max(threads)))
        _, expected = _once(load_module(bench.module, "seq"), small_inputs) if job["verify"] else (0.0, None)
        _, result = _once(module, small_inputs)  # also compiles what has to be compiled
        if job["verify"]:
            problem = bench.check(result, small)
            if problem is None and not bench.same(bench.summarize(expected), bench.summarize(result)):
                problem = f"differs from the sequential result ({bench.show(expected)} against {bench.show(result)})"
            out["verified"] = problem is None
            if problem is not None:
                return {**out, "status": "failed", "reason": f"wrong result for class S: {problem}"}
    except Exception as error:  # noqa: BLE001
        return {**out, "status": "failed", "reason": _problem(error)}

    params = job["params"]
    inputs = bench.make_inputs(params)
    reference = normalize(job["reference"])
    for count in threads if backend.parallel else [1]:
        backend.set_threads(count)
        times: list[float] = []
        outcome: Any = None
        try:
            for _ in range(job["repeats"]):
                seconds, outcome = _once(module, inputs)
                times.append(seconds)
        except Exception as error:  # noqa: BLE001
            return {**out, "status": "failed", "reason": _problem(error)}
        problem = bench.check(outcome, params)
        summary = bench.summarize(outcome)
        if problem is None and reference is not None and not bench.same(reference, summary):
            problem = f"differs from the other implementations ({reference} against {summary})"
        if out["first"] is None and problem is None:
            out["first"] = summary
            reference = reference if reference is not None else summary
        out["measures"].append({"threads": count, "times": times, "value": bench.show(outcome), "error": problem})
        print(f"    {backend.display():<18} {count:>3} threads  {min(times):9.3f} s   {bench.show(outcome)}", flush=True)
    return out


def main() -> None:
    """Read a job from the standard input and print its result."""
    result = work(json.loads(sys.stdin.read()))
    print(MARK + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
