"""Options that the implementations read when they are imported.

The runner sets them before it imports an implementation, so a kernel can be decorated as
`@omp(compile=compile_enabled())` and the same file is used with and without the compiler.
"""

from __future__ import annotations

import os

__all__ = ["TYPED", "compile_enabled", "set_compile"]

_VARIABLE = "OMP4PY_BENCH_COMPILE"


def set_compile(enabled: bool) -> None:  # noqa: FBT001
    """Choose whether the OMP4Py kernels are compiled with Cython when they are decorated.

    Args:
        enabled: `True` to compile, `False` to run them as Python code.
    """
    os.environ[_VARIABLE] = "1" if enabled else "0"


def compile_enabled() -> bool:
    """Tell whether the OMP4Py kernels have to be compiled. Without a choice they are not."""
    return os.environ.get(_VARIABLE, "0") == "1"


CYTHON = {"modifiers": {"cython_import": True}, "modifiers_args": {"cython_import": ["cython"]}}
"""Options of `omp` for the functions that use `cython` (`cython.int`, `cython.ccall`...): the compiled module has only
the function, so the `cython_import` modifier puts the `import cython` in it."""

TYPED = {"compiler_directives": {"boundscheck": False, "wraparound": False, "cdivision": True}}
"""Directives of the Cython compiler for the typed implementations: no check of the indexes and of the divisions, which
are checks that C does not have. The kernels use positive indexes and integers, so the results do not change."""
