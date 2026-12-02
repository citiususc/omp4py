"""Compiling a function with Cython (`@omp(compile=True)`), with the `cython_import` modifier and the `compiler` option.

The compiled module has only the function, so the code that OMP4Py generates has to bring its own imports: the
`cimport` of the runtime, and what the modifier writes (`import cython`, the `cimport` of `libc.math`).
"""

import ast
import math

import pytest

from omp4py.core.preprocessor import cbuild

pytestmark = [pytest.mark.usefixtures("toolchain"), pytest.mark.timeout(900)]

generated: list[str] = []


@pytest.fixture(autouse=True)
def spy(monkeypatch):
    """Keep the code that the default compiler gets (`generated`) and build it with Cython as usual."""
    generated.clear()
    real = cbuild.cythonize

    def cythonize(name, output, module, opt, inplace=True):
        generated.append(ast.unparse(module))
        return real(name, output, module, opt, inplace)

    monkeypatch.setattr(cbuild, "cythonize", cythonize)


def plain_compiler(name, output, module, opt, inplace):
    """A compiler that is not Cython: it only keeps the code, so it must be plain Python."""
    generated.append(ast.unparse(module))
    msg = "stop here"
    raise RuntimeError(msg)


CALLS_C = """
    import cython
    import math
    from omp4py import omp

    def f(n):
        total: cython.double = 0.0
        with omp("parallel for reduction(+:total) num_threads(4)"):
            for i in range(n):
                total += math.sqrt(i)
        return total
"""


def test_the_runtime_is_cimported_and_the_function_runs(compiled):
    """The module of the function has the `cimport` of the runtime, `import cython` and the one of `libc.math`."""
    f = compiled(CALLS_C, modifiers={"cython_import": True})
    assert f(1000) == pytest.approx(sum(math.sqrt(i) for i in range(1000)))
    lines = generated[0].splitlines()
    assert "import cython.cimports.omp4py.runtime as _omp" in lines
    assert "import cython" in lines
    assert "import cython.cimports.libc.math as math" in lines


def test_cython_alone_does_not_cimport_math(compiled):
    """`modifiers_args` chooses the packages: with only `cython` the `libc.math` cimport is not written, so `math`
    stays Python."""
    source = CALLS_C.replace("math.sqrt(i)", "float(i)")
    f = compiled(source, modifiers={"cython_import": True}, modifiers_args={"cython_import": ["cython"]})
    assert f(10) == pytest.approx(45.0)
    assert "import cython.cimports.libc.math as math" not in generated[0].splitlines()


def test_without_the_modifier_the_module_has_no_cython(compiled):
    """Without the modifier the compiled module gets only the runtime `cimport`: OMP4Py does not add `import cython` on
    its own."""
    source = """
        from omp4py import omp

        def f(n):
            total = 0
            with omp("parallel for reduction(+:total) num_threads(3)"):
                for i in range(n):
                    total += i
            return total
    """
    f = compiled(source)
    assert f(100) == 4950
    assert "import cython" not in generated[0].splitlines()
    assert "import cython.cimports.omp4py.runtime as _omp" in generated[0].splitlines()


def test_a_recursive_function_that_is_a_c_function(import_module):
    """`cython.ccall` over `@omp` makes the recursion C calls; it needs the `import cython` of the modifier."""
    module = import_module("""
        import cython
        from omp4py.core.api import OmpType

        @cython.ccall
        @cython.exceptval(check=False)
        @OmpType(alias="OmpType", compile=True, ignore_cache=True, modifiers={"cython_import": True})
        def fib(n: cython.int) -> cython.longlong:
            if n < 2:
                return n
            return fib(n - 1) + fib(n - 2)
    """)
    assert module.fib(20) == 6765


def test_a_compiler_that_is_a_function_gets_plain_python(compiled):
    """A compiler given as `package.module:function` is called instead of Cython, with code that has no `cimport`."""
    generated.clear()
    source = """
        from omp4py import omp

        def f(n):
            with omp("parallel num_threads(2)"):
                pass
    """
    with pytest.raises(RuntimeError, match="stop here"):
        compiled(source, compiler=f"{__name__}:plain_compiler")
    assert "import cython" not in "\n".join(generated[0].splitlines())
    assert "from omp4py import runtime as _omp" in generated[0].splitlines()
