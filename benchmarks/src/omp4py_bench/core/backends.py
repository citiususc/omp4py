"""The implementations that a benchmark can run, and how to find out which ones this Python has.

There are four: the sequential reference (`seq`, always there), `pyomp` (Numba), `omp4py` (OMP4Py without types) and
`omp4py_typed` (OMP4Py with type annotations, which is the one that Cython can optimize). PyOMP needs a Python with the
GIL and OMP4Py a free-threaded one, so they are not usually installed together: each environment runs what it has and
`omp4py-bench report` joins the results.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import io
import sys
from dataclasses import dataclass
from types import ModuleType

from omp4py_bench.core.options import set_compile

__all__ = ["BACKENDS", "Backend", "load_module"]


@dataclass
class Backend:
    """An implementation of the benchmarks.

    Attributes:
        key: Name used in the command line, in the files and in the results.
        label: Name shown in the tables.
        parallel: `False` for the sequential reference.
        reason: Why it cannot be used, `""` if it can.
        note: Something that the user should know about this run (for example, that the GIL is enabled).
    """

    key: str
    label: str
    parallel: bool = True
    reason: str = ""
    note: str = ""

    def check(self, compile_mode: str = "no") -> bool:
        """Find out whether this Python can run the implementation.

        Args:
            compile_mode: `yes` or `no`: whether the OMP4Py kernels are compiled.

        Returns:
            `True` if it can. If not, `reason` says why.
        """
        self.reason = ""
        self.note = ""
        return True

    @property
    def compiled(self) -> bool:
        """Whether the kernels of this implementation are compiled (only OMP4Py can be)."""
        return False

    def display(self) -> str:
        """Give the name of the implementation with its mode, as the tables show it (`OMP4Py (C)`)."""
        return self.label

    def set_threads(self, threads: int) -> None:
        """Set the number of threads that the next parallel region uses.

        Args:
            threads: Number of threads.
        """


class _Seq(Backend):
    def __init__(self) -> None:
        super().__init__("seq", "sequential", parallel=False)


class _Omp4py(Backend):
    def __init__(self, key: str, label: str) -> None:
        super().__init__(key, label)
        self._compiled = False

    @property
    def compiled(self) -> bool:  # noqa: D102
        return self._compiled

    def display(self) -> str:  # noqa: D102
        return f"{self.label} ({'C' if self._compiled else 'py'})"

    def check(self, compile_mode: str = "no") -> bool:  # noqa: D102
        self.reason = ""
        self.note = ""
        if importlib.util.find_spec("omp4py") is None:
            self.reason = "omp4py is not installed"
            return False
        self._compiled = False
        if compile_mode == "yes":
            set_compile(True)  # noqa: FBT003
            noise = io.StringIO()  # Cython writes pages of messages when it cannot compile
            try:
                with contextlib.redirect_stderr(noise), contextlib.redirect_stdout(noise):
                    importlib.import_module("omp4py_bench.core._probe")
                self._compiled = True
            except Exception as error:  # noqa: BLE001  (a missing compiler can fail in many ways)
                why = (str(error).strip() or noise.getvalue().strip()).splitlines()
                why = why[-1][:100] if why else type(error).__name__
                self.reason = f"cannot compile: {why}"
                return False
        set_compile(self._compiled)
        if getattr(sys, "_is_gil_enabled", lambda: True)():
            self.note = (self.note + "; " if self.note else "") + "the GIL is enabled: the threads do not run together"
        return True

    def set_threads(self, threads: int) -> None:  # noqa: D102
        import omp4py  # noqa: PLC0415

        omp4py.omp_set_num_threads(threads)


class _PyOmp(Backend):
    def __init__(self) -> None:
        super().__init__("pyomp", "PyOMP")

    def check(self, compile_mode: str = "no") -> bool:  # noqa: ARG002, D102
        self.reason = ""
        if importlib.util.find_spec("numba") is None:
            self.reason = "pyomp (numba) is not installed"
            return False
        try:
            importlib.import_module("numba.openmp")
        except ImportError as error:
            self.reason = f"numba has no OpenMP support: {error}"
            return False
        return True

    def set_threads(self, threads: int) -> None:  # noqa: D102
        from numba.openmp import omp_set_num_threads  # noqa: PLC0415

        omp_set_num_threads(threads)


BACKENDS: dict[str, Backend] = {
    "seq": _Seq(),
    "omp4py": _Omp4py("omp4py", "OMP4Py"),
    "omp4py_typed": _Omp4py("omp4py_typed", "OMP4Py typed"),
    "pyomp": _PyOmp(),
}
"""All the implementations, by key. The tables list them in this order."""


def load_module(benchmark: str, backend: str) -> ModuleType | None:
    """Import the implementation of a benchmark for a backend.

    Args:
        benchmark: Name of the benchmark.
        backend: Key of the backend.

    Returns:
        The module, or `None` if the benchmark has no implementation for that backend (it is not supported).

    Raises:
        Exception: Whatever the module raises when it is imported, for example a compilation error.
    """
    name = f"omp4py_bench.suite.{benchmark}.impl_{backend}"
    if importlib.util.find_spec(name) is None:
        return None
    return importlib.import_module(name)
