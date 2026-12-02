"""The `cython_import` modifier at the level of the source: the code that it gives.

These tests look at the text of the code that the modifier produces, so they do not need a C compiler. That the code
compiles and runs is checked by the other files of this folder (`test_compile_*`).
"""

import ast
import textwrap

import pytest

from omp4py.core.modifiers.omp.cimports import CythonImport
from omp4py.core.options import Options


def modify(source, compile=True, enabled=True):  # noqa: FBT002
    options = Options(compile=compile, modifiers={"cython_import": enabled})
    module = ast.parse(textwrap.dedent(source))
    if CythonImport.should_run(options):
        module = CythonImport(options, {}).visit(module)
    return ast.unparse(ast.fix_missing_locations(module))


def test_the_use_of_math_is_cimported_from_libc():
    """A use of math in the code is resolved by cimporting libc.math, placed after the import of cython."""
    code = modify(
        """
        def f(x):
            return math.sin(x)
        """,
    )
    assert code.startswith("import cython\nimport cython.cimports.libc.math as math")
    assert "return math.sin(x)" in code


def test_an_import_inside_the_function_is_replaced_by_the_cimport_at_the_top():
    """An import of math inside the function is removed and replaced by the cimport at the module top."""
    code = modify(
        """
        def f(x):
            import math
            return math.cos(x)
        """,
    )
    assert "import cython.cimports.libc.math as math" in code.splitlines()
    assert "import math\n" not in code + "\n"
    assert "pass" in code


def test_from_import_becomes_a_from_cimport():
    """A from-import of a chosen package becomes the equivalent from-cimport with the same names."""
    code = modify(
        """
        def f(x):
            from math import sin, cos
            return sin(x) + cos(x)
        """,
    )
    assert "from cython.cimports.libc.math import sin, cos" in code.splitlines()


def test_the_chosen_packages_are_cimported_even_if_the_code_does_not_use_them():
    """The chosen packages are cimported whether the code uses them or not, so the header is fixed."""
    code = modify(
        """
        def f(x):
            return x + 1
        """,
    )
    assert code.splitlines()[:2] == ["import cython", "import cython.cimports.libc.math as math"]
    assert code.endswith("def f(x):\n    return x + 1")


def cimports(given, source="def f(x):\n    return x\n"):
    options = Options(compile=True, modifiers={"cython_import": True}, modifiers_args={"cython_import": given})
    module = ast.parse(source)
    return ast.unparse(ast.fix_missing_locations(CythonImport(options, {}).visit(module))).splitlines()


def test_a_package_is_given_by_the_path_of_its_cimport():
    """A package is written as the dotted path of its cimport, and its last name is the alias."""
    assert cimports(["libc.stdlib"])[0] == "import cython.cimports.libc.stdlib as stdlib"


def test_a_package_can_have_another_name_with_as():
    """A package may be given an alias with as, and the cimport uses that alias."""
    lines = cimports(["libc.math as m", "libc.stdlib"])
    assert lines[:2] == ["import cython.cimports.libc.math as m", "import cython.cimports.libc.stdlib as stdlib"]


def test_the_imports_of_the_code_find_the_package_by_its_last_name():
    """Imports in the code are matched to the chosen package by its last name and replaced with cimports."""
    source = "def f(x):\n    import math as mm\n    from math import sin\n    return mm.sin(x)\n"
    lines = cimports(["libc.math"], source)
    assert "import cython.cimports.libc.math as mm" in lines
    assert "from cython.cimports.libc.math import sin" in lines
    assert not any(line.strip().startswith(("import math", "from math")) for line in lines)


def test_it_does_nothing_when_it_is_not_enabled():
    """With the modifier disabled the source is returned as it is, with no cimports added."""
    source = "def f(x):\n    return math.sin(x)\n"
    assert modify(source, enabled=False) == "def f(x):\n    return math.sin(x)"


def test_the_runtime_of_omp4py_is_cimported_when_the_code_imports_it():
    """Imports of omp4py.runtime in the code become cimports, so compiled code calls the compiled runtime."""
    source = "from omp4py import runtime as _omp\nfrom omp4py.runtime import barrier\nimport omp4py.runtime as rt\n"
    lines = cimports(["cython"], source)
    assert "import cython.cimports.omp4py.runtime as _omp" in lines
    assert "import cython.cimports.omp4py.runtime as rt" in lines
    assert "from cython.cimports.omp4py.runtime import barrier" in lines
    assert not any("omp4py" in line and "cimports" not in line for line in lines)


def test_the_runtime_is_not_cimported_when_the_code_does_not_import_it():
    """Nothing about omp4py is added when the code does not import the runtime."""
    assert not any("omp4py" in line for line in cimports(["cython"]))


def test_the_imports_go_after_the_docstring_and_the_future_imports():
    """The header goes after the docstring and the __future__ imports, which Python requires to come first."""
    source = '"""Doc."""\nfrom __future__ import annotations\nimport os\ndef f(x):\n    return x\n'
    lines = cimports(["cython"], source)
    assert lines[1:3] == ["from __future__ import annotations", "import cython"]


def test_cython_is_imported_and_not_cimported():
    """Cython itself is a normal import, not a cimport, and it keeps the alias given to it."""
    lines = cimports(["cython", "libc.math"])
    assert lines[:2] == ["import cython", "import cython.cimports.libc.math as math"]
    assert cimports(["cython as cy"])[0] == "import cython as cy"


def test_the_import_of_cython_inside_the_code_goes_to_the_top_of_the_module():
    """An import of cython inside the code is moved to the top, and it is not repeated in the module."""
    source = "def f(x: cython.int):\n    import cython\n    return x\n"
    lines = cimports(["cython"], source)
    assert lines.count("import cython") == 1
    assert lines[0] == "import cython"


def test_insert_header_respects_the_docstring_and_the_future_imports():
    """insert_header puts the nodes after the docstring and the __future__ imports of the module."""
    from omp4py.core.modifiers.engine import insert_header

    module = ast.parse('"""Doc."""\nfrom __future__ import annotations\nx = 1\n')
    insert_header(module, [ast.parse("import cython").body[0]])
    assert [type(n).__name__ for n in module.body] == ["Expr", "ImportFrom", "Import", "Assign"]
