"""Cython-based compilation utilities for transformed `omp4py` modules.

This module provides the integration layer between the `omp4py` AST
transformation system and native extension compilation using Cython
and setuptools.

The `cythonize` function converts a transformed Python AST into a
temporary Python source file, compiles it as a native extension module,
and returns the path to the generated binary.

Compilation is fully configurable through `Options.compiler_args` and
automatically enables directives required for `omp4py` runtime support,
including free-threading compatibility and type inference.

Because compilation support is optional, required dependencies are
loaded lazily and validated at runtime through the optional extras
system.
"""

from __future__ import annotations

import ast
import importlib
import pathlib
import shutil
import sys
import tempfile
import typing

from omp4py.core.imports.extra import require_extra

if typing.TYPE_CHECKING:
    from omp4py.core.options import Options

__all__ = ["build", "compiler_function", "cythonize"]


def compiler_function(path: str) -> typing.Callable[..., str]:
    """Find the function that a `compiler` option names, written as `package.subpackage:function`.

    Args:
        path: The name, like the entry points of Python: the module, a colon, and the function (it can be dotted, for
            an attribute of a class).

    Returns:
        Callable[..., str]: The function.

    Raises:
        ValueError: If the name has no module or no function.
    """
    module, colon, function = path.partition(":")
    if not (module and colon and function):
        msg = f"compiler {path!r} is not `cython` or `package.subpackage:function`"
        raise ValueError(msg)
    target = importlib.import_module(module)
    for part in function.split("."):
        target = getattr(target, part)
    return target


def build(name: str, output: str, module: ast.Module | str, opt: Options, inplace: bool = True) -> str | None:
    """Build the extension of a transformed module with the compiler of the options.

    Args:
        name: Fully qualified module name of the extension.
        output: Directory where the extension has to be left.
        module: Transformed module, or the path of its source.
        opt: Options; `opt.compiler` is `"cython"`, a function (`package.subpackage:function`) that is called with
            these same arguments and returns the path of the extension, or `None`.
        inplace: See `cythonize`.

    Returns:
        The path of the extension, or `None` if the compiler is `None` and nothing was built.
    """
    if opt.compiler is None:
        return None
    if opt.compiler.lower() == "cython":
        return cythonize(name, output, module, opt, inplace)
    return compiler_function(opt.compiler)(name, output, module, opt, inplace)


def cythonize(name: str, output: str, module: ast.Module | str, opt: Options, inplace: bool = True) -> str:
    """Compile a transformed AST module into a native extension.

    The input module can be provided either as an `ast.Module` instance
    or as a path to an existing Python source file. The resulting source
    is compiled with Cython and built using `setuptools` as a
    platform-specific extension module.

    Compilation behavior is controlled through `Options.compiler_args`,
    while additional directives required by `omp4py` are automatically
    injected into the Cython configuration.

    Temporary build files are created inside an isolated temporary
    directory and removed automatically after compilation.

    Args:
        name (str):
            Fully qualified module name used for the generated extension.

        output (str):
            Output directory where the compiled extension module will
            be written.

        module (ast.Module):
            Transformed Python AST module to compile.

        opt (Options):
            Compilation and preprocessing configuration.

        inplace (bool):
            If ``False``, place the compiled extension directly inside
            ``output`` without recreating the package hierarchy from
            ``name``. Defaults to ``False``.

    Returns:
        str:
            Absolute path to the generated extension module binary.

    Raises:
        ImportError:
            If required optional dependencies (`Cython` or `setuptools`)
            are not installed.
    """
    try:
        from Cython.Build import cythonize  # noqa: PLC0415
    except ImportError as _:
        require_extra("compile", "compile", "Cython")
    try:
        import setuptools  # noqa: PLC0415
    except ImportError as _:
        require_extra("compile", "compile", "setuptools")

    args = opt.compiler_args.copy()
    args.setdefault("quiet", not opt.debug)
    args.setdefault("annotate", opt.debug)
    args.setdefault("compiler_directives", {})
    args["compiler_directives"] |= {"freethreading_compatible": True}
    args["compiler_directives"].setdefault("annotation_typing", True)
    args["compiler_directives"].setdefault("infer_types", True)

    from Cython.Compiler import Options as CythonOptions  # noqa: PLC0415

    CythonOptions.error_on_unknown_names = False

    with tempfile.TemporaryDirectory() as tmp:
        source = pathlib.Path(tmp)
        if isinstance(module, ast.Module):
            source /= f"{name}.py"
            source.write_text(ast.unparse(module))
        else:
            source /= pathlib.Path(module).name
            shutil.copy(module, source)

        ext: list[setuptools.Extension] = cythonize(setuptools.Extension(name=name, sources=[source]), **args)
        if not inplace:
            ext[0].name = name.rsplit(".", maxsplit=1)[1]

        if opt.debug:
            shutil.copy(source.with_suffix(".html"), output)

        dist = setuptools.Distribution(
            {
                "name": name,
                "ext_modules": ext,
            },
        )

        cmd = dist.get_command_obj("build_ext")
        cmd.build_lib = output

        cmd.build_temp = tmp
        cmd.ensure_finalized()
        if sys.platform == "win32":  # windows require extra flags
            org = cmd.build_extensions

            def patched() -> None:
                if cmd.compiler.compiler_type == "msvc":
                    for ext in cmd.extensions:
                        ext.extra_compile_args += [
                            "/std:c11",
                            "/experimental:c11atomics",
                        ]
                org()

            cmd.build_extensions = patched

        cmd.run()

    return cmd.get_ext_fullpath(ext[0].name)
