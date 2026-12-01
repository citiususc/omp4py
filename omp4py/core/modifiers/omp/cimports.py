"""Modifier that changes the `import` of a package into its Cython `cimport`, so a compiled function calls C.

When a function is compiled, the module that Cython compiles has only that function, and a `cimport` is only allowed at
the top of a module: the `import math` of your file is not in it, and `math.sin(x)` stays a call to Python (with the
reference counting that every thread does on the `math` module). With a `cimport` of `libc.math` the same call is the C
function `sin`.

This modifier writes that `cimport` for you. For every package that you name it puts at the top of the module the Python
spelling of the `cimport` that Cython understands (`import cython.cimports.libc.math as math`), and it moves there the
`import` statements of those packages that are inside the function. It does not look at how the names are used: if
your code uses `math` for something else, it is your responsibility:

    @omp(compile=True, modifiers={"cython_import": True})
    def f(x):
        return math.sin(x)             # `math` is cimported from libc.math: a call to C

Choose the packages with `modifiers_args`, as a list of the paths of the `cimport` (the name that the code uses is the
last part of the path), each one with an `as` if the code calls it another way:

    modifiers_args={"cython_import": ["libc.math", "libc.stdlib"]}
    modifiers_args={"cython_import": ["libc.math as m"]}

`cython` is a special case: it is not cimported but imported (`import cython`), because it is how Cython is spelled. The
compiled module has only the function, so without this the `cython.int`, `cython.double[:]` or `cython.ccall` of your
function would have no `cython` to refer to.

With `True` and no `modifiers_args` it uses `DEFAULT`: `cython` and `libc.math`. Only the functions of the C library
exist in the cimport: `math.pi` is `M_PI` there. The modifier changes the code into what Cython needs, so enable it only
for code that is going to be compiled (with `compile=True`, or by you). It is off by default.

`omp4py.runtime` is always one of the packages, but it is only cimported if the code imports it (`from omp4py import
runtime`, `import omp4py.runtime as rt`, `from omp4py.runtime import barrier`). It is for the code that you compile
yourself with Cython after OMP4Py transforms it: the preprocessor writes the `cimport` of the runtime on its own when
`compile=True`, and with this modifier when it is not.
"""

from __future__ import annotations

import ast
import typing

from omp4py.core.modifiers.engine import Modifier, insert_header, modifier

if typing.TYPE_CHECKING:
    from omp4py.core.options import Options

__all__ = ["DEFAULT"]

RUNTIME = "omp4py.runtime"
"""The runtime of OMP4Py is always cimported, but only when the code imports it."""

DEFAULT = ["cython", "libc.math"]
"""The packages of a modifier without `modifiers_args`; an extension can add to it."""


@modifier
class CythonImport(Modifier, name="cython_import", requires=[], default=False):
    """Modifier that turns the `import` of some packages into a `cimport`.

    See the module documentation.
    """

    def visit_Module(self, node: ast.Module) -> ast.Module:  # noqa: N802
        """Put at the top of the module the `cimport` of the chosen packages.

        Args:
            node (ast.Module): Module with the function that is going to be compiled.

        Returns:
            ast.Module: The same module, modified.
        """
        self.wanted = packages(self.options) | {RUNTIME: (RUNTIME, "runtime")}
        # Every chosen package is cimported, used or not (an unused `cimport` costs nothing); the `import` statements
        # of the code only add their own names (`import math as m`) and `from` imports.
        self.hoisted: dict[str, ast.stmt] = {
            name: cimport(path, name) for path, name in self.wanted.values() if path != RUNTIME
        }
        node = typing.cast("ast.Module", self.generic_visit(node))
        insert_header(node, self.hoisted.values())
        return node

    def visit_Import(self, node: ast.Import) -> ast.stmt | None:  # noqa: N802
        """Take the chosen packages out of an `import` inside the code: their `cimport` goes to the top of the module.

        Args:
            node (ast.Import): An `import` statement.

        Returns:
            ast.stmt | None: `pass` if every package of the statement was chosen, or the statement without them.
        """
        for alias in node.names:
            if alias.name in self.wanted:
                name = alias.asname or alias.name
                self.hoisted[name] = cimport(self.wanted[alias.name][0], name)
        node.names = [alias for alias in node.names if alias.name not in self.wanted]
        return node if node.names else ast.copy_location(ast.Pass(), node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> ast.stmt:  # noqa: N802
        """Move a `from math import sin` inside the code to the top of the module as a `cimport` of the same names.

        Also `from omp4py import runtime`, which is `import omp4py.runtime`.

        Args:
            node (ast.ImportFrom): A `from ... import` statement.

        Returns:
            ast.stmt: `pass` if the package is one of the chosen ones, or the same statement.
        """
        if node.level or node.module is None:
            return node
        if node.module in self.wanted:
            self.hoisted[f"from {node.module} {[a.name for a in node.names]}"] = ast.ImportFrom(
                module_of(self.wanted[node.module][0]), node.names, 0,
            )
            return ast.copy_location(ast.Pass(), node)
        kept = []
        for alias in node.names:  # `from omp4py import runtime`: the package is `omp4py.runtime`
            package = f"{node.module}.{alias.name}"
            if package in self.wanted:
                name = alias.asname or alias.name
                self.hoisted[name] = cimport(self.wanted[package][0], name)
            else:
                kept.append(alias)
        node.names = kept
        return node if kept else ast.copy_location(ast.Pass(), node)


def packages(options: Options) -> dict[str, tuple[str, str]]:
    """Give the packages to cimport: the Python name of each one, with its `cimport` path and the name to use.

    Args:
        options (Options): Active preprocessing configuration.

    Returns:
        dict[str, tuple[str, str]]: For `["libc.math", "libc.stdlib as std"]`,
            `{"math": ("libc.math", "math"), "stdlib": ("libc.stdlib", "std")}`.
    """
    given = options.modifiers_args.get("cython_import") or DEFAULT
    result = {}
    for item in [given] if isinstance(given, str) else given:
        path, _, name = item.partition(" as ")
        path = path.strip()
        package = path.rsplit(".", maxsplit=1)[-1]
        result[package] = (path, name.strip() or package)
    return result


def module_of(path: str) -> str:
    """Give the module that has to be imported for a package: `cython` is imported as it is, the others are cimported.

    Args:
        path: Path of the package, as the user wrote it.

    Returns:
        str: The module to import, `cython` or `cython.cimports.<path>`.
    """
    return path if path == "cython" else f"cython.cimports.{path}"


def cimport(path: str, name: str) -> ast.stmt:
    """Build `import cython.cimports.<path> as <name>` (`import cython` for `cython`).

    Args:
        path: Path of the package in `cython.cimports`.
        name: Name that the code uses.

    Returns:
        ast.stmt: The `import` statement.
    """
    return ast.Import([ast.alias(module_of(path), name if name != module_of(path) else None)])
