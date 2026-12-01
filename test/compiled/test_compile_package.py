"""A package compiled by OMP4Py: `omp(pkg=__package__, compile=True)`, with and without the `cython_import` modifier.

In package mode each module is compiled as a whole, so its own `import cython` and `import math` are at the top of the
module. The transformed source of each module is left in the `__omp__` folder of the package, and the extension is built
from it and left next to it.
"""

import importlib
import sys
import textwrap
from pathlib import Path

import pytest

pytestmark = [pytest.mark.usefixtures("toolchain"), pytest.mark.timeout(900)]

KERNELS = '''
"""Kernels of the package."""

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


def count(n: int) -> int:
    c = 0
    with omp("parallel for reduction(+:c) num_threads(3)"):
        for i in range(n):
            c += 1
    return c
'''


def make_package(workdir: Path, name: str, options: str) -> None:
    package = workdir / name
    package.mkdir()
    (package / "__init__.py").write_text(
        # a new `OmpType`: `omp(pkg=..., compile=True)` would also change the options of the `omp` of the other tests
        f"from omp4py.core.api import OmpType\n\nOmpType(compile=True{options})(pkg=__package__)\n", encoding="utf-8"
    )
    (package / "kernels.py").write_text(textwrap.dedent(KERNELS).strip() + "\n", encoding="utf-8")


@pytest.fixture
def package(workdir, request):
    """Create the package `pkg_<n>` with the options of the test, import it and give back its `kernels` module."""
    created = []

    def create(name: str, options: str = ""):
        make_package(workdir, name, options)
        created.append(name)
        importlib.invalidate_caches()
        return importlib.import_module(f"{name}.kernels")

    yield create
    for name in created:
        for module in [m for m in sys.modules if m == name or m.startswith(name + ".")]:
            del sys.modules[module]


def test_the_modules_of_the_package_are_compiled(package):
    """Every module of the package is an extension and its functions give the same results."""
    kernels = package("pkg_plain")
    assert Path(kernels.__file__).suffix in (".so", ".pyd")
    assert kernels.count(1000) == 1000
    assert kernels.total(100) == pytest.approx(sum(i**0.5 for i in range(100)))


def test_the_transformed_source_has_the_cimport_of_the_runtime(package):
    """The `__omp__` source that is built has the `cimport` after the docstring and `from __future__`."""
    kernels = package("pkg_runtime")
    source = (Path(kernels.__file__).parent / "kernels.py").read_text(encoding="utf-8")
    lines = source.splitlines()
    # the API and the key of the original: they say if the file is up to date
    assert lines[0].startswith("# omp4py: api=")
    assert lines[1] == '"""Kernels of the package."""'
    assert lines[2] == "from __future__ import annotations"
    assert "import cython.cimports.omp4py.runtime as _omp" in lines


def test_with_the_modifier_math_is_cimported_from_the_c_library(package):
    """In package mode the `import math` and `import cython` of the module are the ones that the modifier moves."""
    kernels = package("pkg_modifier", ', modifiers={"cython_import": True}')
    source = (Path(kernels.__file__).parent / "kernels.py").read_text(encoding="utf-8")
    lines = source.splitlines()
    assert "import cython.cimports.libc.math as math" in lines
    assert "import math" not in lines
    assert lines.count("import cython") == 1  # the one of the module, not a second one
    assert kernels.total(100) == pytest.approx(sum(i**0.5 for i in range(100)))
    assert kernels.count(100) == 100
