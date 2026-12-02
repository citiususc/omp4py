"""What a benchmark is: its parameters, its sizes and how its results are checked.

A benchmark is a package in `omp4py_bench/suite/<name>/`. Its `__init__.py` creates a `Benchmark` (this file) with the
description and the sizes, and each implementation is a module `impl_<backend>.py` with two functions:

- `prepare(inputs)` (optional): builds what the kernel needs from the inputs of the benchmark. It is not timed, so it
  is the place to copy arrays that the kernel changes.
- `run(state)`: the kernel. It is timed, and returns the result that `check` and `same` look at.

A benchmark that cannot be written for a backend has no `impl_<backend>.py` and lists the reason in `unsupported`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = ["CLASSES", "Benchmark"]

CLASSES = ("S", "W", "A", "B", "C")
"""Sizes, from the smallest (a few seconds in a laptop) to the largest (a node of a cluster), as in the NAS."""


@dataclass
class Benchmark:
    """A benchmark program.

    Attributes:
        name: Short name, as in the command line and in the folder of the benchmark.
        title: Name shown in the reports.
        description: What it computes.
        directives: The OpenMP directives and clauses that it uses.
        classes: Parameters of each size class (`S`, `W`, `A`, `B`, `C`). Every class has the same keys.
        meanings: What each parameter is, for the list of parameters that is printed.
        work: Relative amount of work of a set of parameters. It is used to guess the time of a size from the time of
            another one (`--size auto`), so it only has to be proportional.
        make_inputs: Builds the inputs from the parameters, the same for every backend (random data, a graph...).
        check: Looks at a result and returns a message if it is wrong, or `None` if it is right.
        summarize: Reduces a result to something small that can be written as JSON (a number, a checksum): the results
            of the implementations are compared through it, and it is what travels between processes. By default the
            result itself.
        same: Tells whether two summaries of the same inputs are the same (within a tolerance).
        show: Short text for a result, to print in the reports.
        unsupported: Reason why a backend cannot run the benchmark, by backend key.
        fixed: Parameters that the user cannot change with `--set`, with the reason (they are what defines the
            benchmark, or the implementations do not use them in it).
        memory: `True` if the memory that it needs grows a lot with the class (the data are objects of Python or a graph),
            so that `run --skip-memory` leaves it out.
        notes: Anything else that the user should know.
        requires: Python packages that the benchmark needs and are optional (`mpi4py`); it is skipped without them.
        in_process: `True` if the benchmark has to run in the process that is launched (an MPI program: `mpirun` starts
            the processes, and a process that the runner starts for the implementation would not be one of them).
        package: Folder of the implementations, when it is not the name. Several benchmarks (a loop with a static and
            with a dynamic schedule) can share the same implementations and differ in their parameters.
    """

    name: str
    title: str
    description: str
    directives: tuple[str, ...]
    classes: Mapping[str, Mapping[str, Any]]
    meanings: Mapping[str, str]
    work: Callable[[Mapping[str, Any]], float]
    make_inputs: Callable[[Mapping[str, Any]], Any] = lambda params: dict(params)  # noqa: E731
    check: Callable[[Any, Mapping[str, Any]], str | None] = lambda result, params: None  # noqa: E731
    summarize: Callable[[Any], Any] = lambda result: result  # noqa: E731
    same: Callable[[Any, Any], bool] = lambda a, b: a == b  # noqa: E731
    show: Callable[[Any], str] = str
    unsupported: Mapping[str, str] = field(default_factory=dict)
    fixed: Mapping[str, str] = field(default_factory=dict)
    memory: bool = False
    notes: str = ""
    package: str = ""
    requires: tuple[str, ...] = ()
    in_process: bool = False

    @property
    def module(self) -> str:
        """Name of the folder with the implementations."""
        return self.package or self.name

    def parameters(self, size: str, overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Give the parameters of a size class, with the values that the user has changed.

        Args:
            size: Size class.
            overrides: Parameters that replace the ones of the class.

        Returns:
            The parameters.

        Raises:
            KeyError: If the class or a parameter does not exist, or the parameter cannot be changed.
        """
        if size not in self.classes:
            msg = f"{self.name} has no class {size!r} (classes: {', '.join(self.classes)})"
            raise KeyError(msg)
        params = dict(self.classes[size])
        for key, value in (overrides or {}).items():
            if key not in params:
                msg = f"{self.name} has no parameter {key!r} (parameters: {', '.join(params)})"
                raise KeyError(msg)
            if key in self.fixed:
                msg = f"{self.name} cannot change {key!r}: {self.fixed[key]}"
                raise KeyError(msg)
            params[key] = value
        return params


def close(a: float, b: float, tolerance: float = 1e-9) -> bool:
    """Tell whether two numbers are the same within a relative tolerance.

    Args:
        a: A number.
        b: Another number.
        tolerance: Relative tolerance.
    """
    return math.isclose(a, b, rel_tol=tolerance, abs_tol=tolerance)
