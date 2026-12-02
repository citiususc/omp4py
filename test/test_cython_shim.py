"""The `cython` module that OMP4Py puts in place when Cython is not used (the pure Python runtime)."""

import sys

import omp4py.core.imports.pure  # noqa: F401  (it installs the shim)


def test_cimports_is_an_attribute_of_the_cython_shim():
    """`import cython.cimports.libc.math as m` looks `cimports` up in the module `cython`, so it has to be there."""
    cython = sys.modules["cython"]
    if not hasattr(cython, "cimports"):
        raise AssertionError("cython.cimports is missing")
    assert cython.cimports.libc.math.sqrt(4.0) == 2.0
