"""The source of a module transformed by OMP4Py and compiled by hand with Cython.

This is the use of `compiler=None`: OMP4Py prepares the code as for compiling (the `cimport`s) and does not build it;
the user builds it. The same call with the `cython_import` modifier is the way to ask for it when `compile` is not set.
"""

import importlib.machinery
import importlib.util
from pathlib import Path

import pytest

from omp4py.core.options import Options
from omp4py.core.preprocessor.cbuild import cythonize
from omp4py.core.preprocessor.preprocessor import process_source

pytestmark = [pytest.mark.usefixtures("toolchain"), pytest.mark.timeout(900)]

SOURCE = '''"""Module with a docstring."""

from __future__ import annotations

import cython
import math

from omp4py import omp


def total(n: cython.int) -> cython.double:
    s: cython.double = 0.0
    with omp("parallel for reduction(+:s) num_threads(4)"):
        for i in range(n):
            s += math.sqrt(i)
    return s
'''


def transform(workdir: Path, name: str, **options) -> tuple[Options, Path, str]:
    opt = Options(**options)
    path = workdir / "transformed" / f"{name}.py"
    code = process_source(SOURCE, str(path), opt)
    return opt, path, code


def build_and_import(workdir: Path, name: str, opt: Options, path: Path):
    output = workdir / "build"
    output.mkdir(exist_ok=True)
    cythonize(name, str(output), str(path), opt)
    spec = importlib.machinery.PathFinder.find_spec(name, [str(output)])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_with_compiler_none_the_code_is_ready_for_cython(workdir):
    """`compiler=None` writes the code as for compiling, after the docstring and the `from __future__` imports."""
    _, path, code = transform(workdir, "ready", compile=True, compiler=None)
    lines = code.splitlines()
    # the API and the key of the original: they say if the file is up to date
    assert lines[0].startswith("# omp4py: api=")
    assert lines[1] == '"""Module with a docstring."""'
    assert lines[2] == "from __future__ import annotations"
    assert lines[3] == "import cython.cimports.omp4py.runtime as _omp"
    assert path.read_text(encoding="utf-8") == code


def test_the_code_that_none_prepares_compiles_and_runs(workdir):
    """The code that `compiler=None` leaves is valid for Cython: built by hand with `cythonize` it imports and gives
    the right result."""
    opt, path, _ = transform(workdir, "by_hand", compile=True, compiler=None)
    module = build_and_import(workdir, "by_hand", opt, path)
    assert module.total(500) == pytest.approx(sum(i**0.5 for i in range(500)))


def test_the_modifier_asks_for_the_cimport_without_compile(workdir):
    """The modifier alone also writes the `cimport` of the runtime, for code that is compiled somewhere else."""
    _, _, code = transform(workdir, "asked", modifiers={"cython_import": True})
    lines = code.splitlines()
    assert "import cython.cimports.omp4py.runtime as _omp" in lines
    assert "import cython.cimports.libc.math as math" in lines
    runtime = lines.index("import cython.cimports.omp4py.runtime as _omp")
    assert lines.index("from __future__ import annotations") < runtime


def test_the_code_of_the_modifier_compiles_and_calls_c(workdir):
    """The `import math` of the source is replaced by the `cimport` of `libc.math`, and the code still builds."""
    opt, path, code = transform(workdir, "with_math", compile=True, compiler=None, modifiers={"cython_import": True})
    assert "import math\n" not in code + "\n"
    module = build_and_import(workdir, "with_math", opt, path)
    assert module.total(500) == pytest.approx(sum(i**0.5 for i in range(500)))


def test_without_compile_the_runtime_is_a_normal_import(workdir):
    """Code that is not going to be compiled keeps the Python import of the runtime, which is the one that Python can
    run."""
    _, _, code = transform(workdir, "pure")
    assert "from omp4py import runtime as _omp" in code.splitlines()
    assert "cimports" not in code
