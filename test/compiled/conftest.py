"""Fixtures to compile code with Cython in the tests of this folder.

Compiling needs Cython, setuptools, a C compiler and the native runtime of omp4py (the compiled code links against it),
so the tests that compile skip themselves when something is missing. Compiling takes seconds, so each of those tests
has a long `timeout` mark.
"""

import hashlib
import importlib.util
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

import omp4py
from omp4py.core.api import OmpType
from omp4py.core.options import Options

__all__ = []


PROBE = """
#include <Python.h>
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "probe_extension", NULL, -1, NULL};
PyMODINIT_FUNC PyInit_probe_extension(void) { return PyModule_Create(&module); }
"""


def can_build_extensions(directory: Path) -> bool:
    """Tell whether a C extension can be built here, by building a minimal one with the API of setuptools."""
    import setuptools  # noqa: PLC0415

    source = directory / "probe_extension.c"
    source.write_text(PROBE, encoding="utf-8")
    dist = setuptools.Distribution(
        {"name": "probe", "ext_modules": [setuptools.Extension("probe_extension", [str(source)])]},
    )
    command = dist.get_command_obj("build_ext")
    command.build_lib = command.build_temp = str(directory / "build")
    try:
        command.ensure_finalized()
        command.run()
    except Exception:  # noqa: BLE001  (no compiler, no headers... the reason does not matter)
        return False
    return True


def native_runtime() -> bool:
    """Tell whether the runtime of omp4py is the compiled one."""
    return "cython" in type(omp4py.omp_get_schedule).__name__


@pytest.fixture(scope="session")
def toolchain(tmp_path_factory: pytest.TempPathFactory, request: pytest.FixtureRequest) -> None:
    """Skip the test if the code cannot be compiled here, and always with `--pure`."""
    if request.config.getoption("pure"):
        pytest.skip("--pure runs the pure Python runtime, and the compiled code links against the native one")
    pytest.importorskip("Cython")
    pytest.importorskip("setuptools")
    if not native_runtime():
        pytest.skip("the compiled code links against the native runtime of omp4py, and it is not built")
    if not can_build_extensions(tmp_path_factory.mktemp("probe")):
        pytest.skip("a C extension cannot be built here (no C compiler, or no headers of Python)")


@pytest.fixture
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A directory for the files of the test; the compiled functions are cached in it too."""
    monkeypatch.setattr(Options, "cache", str(tmp_path / "cache"))
    monkeypatch.syspath_prepend(str(tmp_path))
    return tmp_path


@pytest.fixture
def import_module(workdir: Path) -> Any:
    """Write a module from text, import it (new name every time) and give it back."""

    def create(source: str) -> Any:
        """Write `source` as a module of the work directory and import it."""
        code = textwrap.dedent(source).strip() + "\n"
        name = "compiled_test_" + hashlib.sha1(code.encode()).hexdigest()[:12]
        path = workdir / f"{name}.py"
        path.write_text(code, encoding="utf-8")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    return create


@pytest.fixture
def compiled(import_module: Any) -> Any:
    """Compile the function `f` of a module written from text with `omp(compile=True, **options)`."""

    def create(source: str, **options: Any) -> Any:
        """Import the module of `source` and compile its function `f` with `options`."""
        module = import_module(source)
        return OmpType(compile=True, ignore_cache=True, **options)(module.f)

    return create
