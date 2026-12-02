"""The `compiler` option: Cython, a function written as `package.subpackage:function`, or `None`."""

import ast

import pytest

from omp4py import omp
from omp4py.core.api import OmpType
from omp4py.core.options import Options
from omp4py.core.preprocessor.cbuild import build, compiler_function
from omp4py.core.preprocessor.preprocessor import runtime_import

calls = []


def fake_compiler(name, output, module, opt, inplace):
    calls.append((name, output, module, opt, inplace))
    return "/the/extension"


def test_the_code_is_prepared_for_cython_with_cython_and_with_none_but_not_with_a_function():
    """`cython_code` decides the flavour of the generated code: Cython's for `cython` and `None`, plain Python for a
    function."""
    assert Options(compile=True).cython_code
    assert Options(compile=True, compiler="Cython").cython_code
    assert Options(compile=True, compiler=None).cython_code
    assert not Options(compile=True, compiler="a.b:c").cython_code
    assert not Options(compile=False, compiler=None).cython_code


def test_the_runtime_is_cimported_when_the_code_is_prepared_for_cython():
    """The runtime is a `cimport` in the code for Cython and a normal import in the rest, because only Cython reads
    cimports."""
    assert isinstance(runtime_import(Options(compile=True, compiler=None)), ast.Import)
    assert isinstance(runtime_import(Options(compile=True, compiler="a.b:c")), ast.ImportFrom)
    assert isinstance(runtime_import(Options(compile=False)), ast.ImportFrom)


def test_a_compiler_is_found_with_the_syntax_of_the_entry_points():
    """The `compiler` option uses the syntax of the entry points, `package.subpackage:function`, and a dotted path
    after the colon."""
    assert compiler_function(f"{__name__}:fake_compiler") is fake_compiler
    assert compiler_function("os:path.join").__name__ == "join"


@pytest.mark.parametrize("path", ["mymodule", ":function", "module:"])
def test_a_compiler_without_a_module_or_a_function_is_refused(path):
    """A name that is not `module:function` is an error that tells the syntax, instead of an obscure ImportError."""
    with pytest.raises(ValueError, match="package.subpackage:function"):
        compiler_function(path)


def test_the_function_of_the_compiler_is_called_instead_of_cython():
    """A compiler that is a function replaces Cython: it gets the name, output directory, module, options and
    `inplace`."""
    calls.clear()
    module = ast.parse("x = 1")
    opt = Options(compile=True, compiler=f"{__name__}:fake_compiler")
    assert build("name", "out", module, opt, inplace=False) == "/the/extension"
    assert calls == [("name", "out", module, opt, False)]


def test_with_none_nothing_is_called_and_nothing_is_built():
    """With compiler `None` the system prepares the code but calls no compiler and builds nothing."""
    calls.clear()
    assert build("name", "out", ast.parse("x = 1"), Options(compile=True, compiler=None)) is None
    assert calls == []


def untouched(x):
    with omp("parallel"):
        pass
    return x


def test_a_function_is_left_as_it_is_when_the_compiler_is_none():
    """With `compile=True` and compiler `None` there is no extension to load, so the function stays the original one."""
    # `omp(compile=...)` would change the options of the `omp` that every test uses: use a new one
    assert OmpType(compile=True, compiler=None, ignore_cache=True)(untouched) is untouched
