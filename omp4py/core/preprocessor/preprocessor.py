"""OpenMP preprocessing.

This module provides the high-level entry points for applying the
OpenMP-like transformation system to Python code.

It acts as the central orchestration layer that connects:
- Source extraction utilities (`obj2ast`)
- AST modifier stages (`ModifierEngine`)
- AST-based transformation engine (`OmpTransformer`)
- Runtime and optional compiled code generation

The preprocessor supports multiple input modes:
- Python source files
- Raw source code strings
- Python objects (functions or classes)

All inputs are normalized into an AST representation and passed through
the preprocessing pipeline.

The transformation pipeline is divided into multiple stages:

1. Pre-transformation modifiers:
   Optional AST modifiers may run before OpenMP transformation to adapt,
   normalize, optimize, or extend the source tree.

2. OpenMP transformation:
   The `OmpTransformer` rewrites OpenMP-like constructs into standard
   Python AST nodes combined with runtime support calls.

3. Post-transformation modifiers:
   Additional modifiers may run after the main transformation stage to
   apply backend-specific optimizations, typing rewrites, or compilation
   adjustments.

The resulting transformed code can then be:
- Executed directly in pure Python mode
- Cached as generated Python source
- Compiled into native extensions using Cython

The modifier system is fully configurable through preprocessing options
and allows custom transformation passes to be integrated into the
pipeline.
"""

from __future__ import annotations

import ast
import contextlib
import functools
import hashlib
import os
import sys
import threading
import typing
from collections.abc import Callable
from importlib.machinery import ModuleSpec, PathFinder, SourceFileLoader
from importlib.util import module_from_spec
from pathlib import Path
from types import CodeType

from omp4py.core.imports.loader import OMP_FOLDER, load_extensions
from omp4py.core.modifiers.engine import ModifierEngine, insert_header
from omp4py.core.preprocessor import obj2ast
from omp4py.core.preprocessor.cbuild import build
from omp4py.core.preprocessor.header import make_header, source_key
from omp4py.core.preprocessor.transformers import OmpTransformer

if typing.TYPE_CHECKING:
    from types import ModuleType

    from omp4py.core.options import Options

__all__ = ["process_file", "process_object", "process_source"]


def _with_filename(code: CodeType, filename: str) -> CodeType:
    """Give a code object, and the ones inside, the name of a file.

    The import system puts the name of the cached `.py` in the code that it loads from a `.pyc`, and a traceback has to
    show the file that the function was written in.

    Args:
        code (CodeType): Code object.
        filename (str): Name of the original file.

    Returns:
        CodeType: A code object with the same code and the new file name.
    """
    consts = tuple(_with_filename(c, filename) if isinstance(c, CodeType) else c for c in code.co_consts)
    return code.replace(co_filename=filename, co_consts=consts)


def write_file(path: Path, text: str) -> bool:
    """Write a file in UTF-8 without a process that reads it at the same time seeing half of it.

    The text goes to a temporary file that is then moved, and an error (a folder that cannot be written, for example
    when the package is installed as root) is not raised.

    Args:
        path (Path): The file.
        text (str): Its content.

    Returns:
        bool: Whether the file was written.
    """
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
    except OSError:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        return False
    return True


def runtime_import(opt: Options) -> ast.stmt:
    """Build the statement that gives the generated code its `_omp`, the runtime.

    When the code is compiled, or the `cython_import` modifier says that it will be (by the user, with Cython), it is
    a `cimport`, so the calls to the runtime are C calls. It has to be written
    `import cython.cimports.omp4py.runtime as _omp`: with `from cython.cimports.omp4py import runtime as _omp`, or with
    the normal `from omp4py import runtime as _omp`, Cython (3.3) treats `_omp` as a Python object and every call of the
    runtime is a search of an attribute.

    Args:
        opt (Options): Preprocessing options.

    Returns:
        ast.stmt: The `import` statement to put at the top of the generated code.
    """
    if opt.cython_code or opt.modifiers.get("cython_import"):
        return ast.Import([ast.alias("cython.cimports.omp4py.runtime", "_omp")])
    return ast.ImportFrom("omp4py", names=[ast.alias("runtime", "_omp")], level=0)


def compile_object[T: Callable[..., typing.Any] | type](
    arg: T, opt: Options, module: ast.Module, data: str, fullname: str,
) -> T:
    """Build the extension of an object (unless it is cached) and load it.

    Args:
        arg (T): Function or class to compile.
        opt (Options): Preprocessing options, with `compile` enabled.
        module (ast.Module): Module with the definition of the object.
        data (str): Source text.
        fullname (str): Name of the extension.

    Returns:
        T: The compiled object, or `arg` itself if the compiler is `None` (nothing is built).
    """
    name = arg.__name__
    spec = PathFinder.find_spec(fullname, [opt.cache])

    if spec is None or spec.cached or opt.ignore_cache:
        result_module: ast.Module = process(module, data, opt, name)
        insert_header(module, [runtime_import(opt)])
        ast.fix_missing_locations(module)
        build(fullname, opt.cache, result_module, opt)

    if opt.compiler is None:  # nothing was built, so there is no extension to load: the function stays as it is
        return arg

    spec = typing.cast("ModuleSpec", PathFinder.find_spec(fullname, [opt.cache]))

    ext_module = module_from_spec(spec)
    ext_module.__dict__.update(sys.modules[arg.__module__].__dict__)
    if spec.loader:
        spec.loader.exec_module(ext_module)

    return ext_module.__dict__[name]


def process_object[T: Callable[..., typing.Any] | type](arg: T, opt: Options) -> T:
    """Preprocess a Python callable or class and return the transformed object.

    The input object is converted into source code and an AST, processed by
    the OpenMP transformation pipeline, compiled, and executed in the
    original module namespace. The transformed definition replaces the
    original one in the generated result.

    Args:
        arg (T): Function or class to preprocess.
        opt (Options): Preprocessing options.

    Returns:
        T: The transformed function or class.
    """
    name: str = getattr(arg, "__name__", "<None>")
    if name.startswith("<"):  # `<lambda>`
        msg = "invalid function"
        raise ValueError(msg)
    if "." in getattr(arg, "__qualname__", name):  # `outer.<locals>.inner` or `Class.method`
        msg = (
            f"'{opt.alias}' cannot decorate a function that is inside another one or a method: "
            "decorate the outer function, or the class"
        )
        raise SyntaxError(msg)

    opt.filename, data, module = obj2ast.from_object(arg)

    from omp4py import __version__  # noqa: PLC0415 (the package imports this module)

    # What decides the generated code (the source and the options), and the version of omp4py: this cache is temporary
    path_hash: str = hashlib.sha256(f"{source_key(data, opt)}|{__version__}".encode()).hexdigest()[:12]
    # The name of a compiled module cannot have dots: a function of a package (`pkg.mod`) would be searched as a
    # sub-module, and the extension would not be found.
    fullname: str = f"p{path_hash}_{arg.__module__.replace('.', '_')}_{name}"
    cache_dir = Path(opt.cache)
    cache_dir.mkdir(parents=True, exist_ok=True)

    if opt.compile:
        return compile_object(arg, opt, module, data, fullname)

    pyfile = (cache_dir / fullname).with_suffix(".py")

    @functools.cache
    def tree() -> ast.Module:  # the transformation runs once, and only when it is needed
        return ast.fix_missing_locations(process(module, data, opt, name))

    if not pyfile.exists() or opt.ignore_cache:
        write_file(pyfile, ast.unparse(tree()))

    def to_code(*_: object, **kwargs: int) -> CodeType:
        return compile(tree(), opt.filename, "exec", dont_inherit=True, optimize=kwargs.get("_optimize", -1))

    # Python's loader keeps the code in the .pyc and checks the .pyc against the .py, the header is its business
    loader = SourceFileLoader(fullname, str(pyfile))
    loader.source_to_code = to_code  # ty:ignore[invalid-assignment]
    try:
        codecache = _with_filename(loader.get_code(fullname), opt.filename)
    except (OSError, EOFError, ImportError, ValueError):
        codecache = to_code()

    module_globals: ModuleType = sys.modules[arg.__module__]
    module_globals.__dict__["_omp"] = sys.modules["omp4py.runtime"]
    exec(codecache, module_globals.__dict__)  # noqa: S102

    return module_globals.__dict__[name]


def process_source(data: str, filename: str, opt: Options, built: bool = False) -> str:
    """Preprocess Python source code and return the transformed result code.

    The source code is parsed into an abstract syntax tree and passed
    through the OpenMP transformation pipeline.

    Args:
        data (str): Python source code.
        filename (str): Filename associated with the source to store
                        the result if path is writable.
        opt (Options): Preprocessing options.
        built (bool): Whether the module is processed when the package is built (`omp(py=...)`): its first line has no
            key, as it will not change (see `header`).

    Returns:
        str: Transformed module source code, with its first line.
    """
    target = Path(filename)
    source: Path = target
    if source.parent.name == OMP_FOLDER:
        source = source.parent.parent / source.name

    opt.filename = str(source)
    module: ast.Module = process(ast.parse(data, opt.filename), data, opt)
    insert_header(module, [runtime_import(opt)])
    ast.fix_missing_locations(module)
    result_code = f"{make_header(data, opt, key=not built)}\n{ast.unparse(module)}"

    # The folder of the package may not be writable (an installation as root): the code is still returned, and the
    # loader uses it from memory
    write_file(target, result_code)
    return result_code


def process_file(filename: str, opt: Options) -> str:
    """Preprocess a Python source file and write the transformed code.

    The input file is read, transformed, and written into the generated
    `__omp__` directory using the same filename.

    Args:
        filename (str): Path to the Python file to preprocess.
        opt (Options): Preprocessing options.

    Returns:
        str: Path to the generated transformed file.
    """
    omp_path = Path(filename).parent / OMP_FOLDER / Path(filename).name  # same as loader
    process_source(Path(filename).read_text(encoding="utf-8"), str(omp_path), opt, built=True)
    if not omp_path.is_file():  # `process_source` does not fail when it cannot write: here the file is the goal
        msg = f"cannot write the processed file {omp_path}"
        raise OSError(msg)
    return str(omp_path)


def process(module: ast.Module, full_source: str, opt: Options, name: str | None = None) -> ast.Module:
    """Apply the OpenMP transformation pipeline to an AST module.

    This is the internal entry point used by all preprocessing modes. It
    creates an `OmpTransformer`, applies all AST rewrites, and optionally
    writes the transformed source to a debug dump file.

    Args:
        module (ast.Module): Input module AST.
        full_source (str): Original source code.
        opt (Options): Preprocessing options.
        name (str | None): Name of the function or class being processed, if any. It is used
            to name the default dump file so that each object gets its own file.

    Returns:
        ast.Module: Transformed module AST.
    """
    load_extensions()
    transformer: OmpTransformer = OmpTransformer(full_source, module, opt)
    modifier_engine = ModifierEngine(opt)

    modifier_engine.stage(module)
    new_module = transformer.transform()
    modifier_engine.stage(new_module, "omp_transformer")

    if opt.dump:
        dump: str | bool = opt.dump
        if isinstance(dump, bool):
            filename = Path(opt.filename)
            part = f"_{name}" if name else ""
            dump = str(filename.with_name(f"{filename.stem}{part}_omp_dump{filename.suffix}"))

        with open(dump, "w") as f:
            f.write(ast.unparse(new_module))
    return new_module
