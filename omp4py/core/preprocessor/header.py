"""The first line of a processed module: the API that it was made for and, if the loader made it, its key.

A module that is processed (`<package>/__omp__/<module>.py`) starts with `# omp4py: api=<x.y>` and, when the package
loader made it at import time, ` key=<digest>`. The loader reads that line to know if it can use the file:

- The `key` is the hash of the original source and of the options, so a file with a key is used if they did not change.
- A file that `omp(py=...)` made when the package was built has no key: it will not change, so only the API is checked
  (`api_compatible`).
"""

from __future__ import annotations

import hashlib
import json
import typing

if typing.TYPE_CHECKING:
    from omp4py.core.options import Options

__all__ = ["HEADER", "api_compatible", "make_header", "parse_header", "source_key"]


def source_key(data: str, opt: Options) -> str:
    """Give the identity of a processed source: what decides the code that is generated from it.

    The version of OMP4Py is not part of it (see `api_compatible`), so a package that was processed at build time keeps
    working with other versions of OMP4Py.

    Args:
        data (str): Source text of the module.
        opt (Options): Preprocessing options.

    Returns:
        str: A hexadecimal digest.
    """
    options = {
        "pure": opt.pure,
        "alias": opt.alias,
        "device": opt.device,
        "compile": opt.compile,
        "compiler": opt.compiler,
        "modifiers": opt.modifiers,
        "modifiers_args": opt.modifiers_args,
        "parsers": opt.parsers,
    }
    text = data + "\n" + json.dumps(options, sort_keys=True, default=repr)
    return hashlib.sha256(text.encode()).hexdigest()


HEADER = "# omp4py: "
"""Start of the first line of a processed module: `# omp4py: api=<x.y>` and, if the loader made it, ` key=<digest>`."""


def make_header(data: str, opt: Options, key: bool = True) -> str:
    """Build the first line of a processed module.

    A module that the package loader processes when it is imported has the `key` of its source and options, to know
    if it is up to date. One that `omp(py=...)` processed when the package was built has none: it will not change, so
    it is only checked that its API is compatible.

    Args:
        data (str): Source text of the module.
        opt (Options): Preprocessing options.
        key (bool): Whether the line has the key.

    Returns:
        str: The line, without the end of line.
    """
    from omp4py import __api_version__  # noqa: PLC0415 (the package imports this module)

    line = f"{HEADER}api={__api_version__}"
    return f"{line} key={source_key(data, opt)}" if key else line


def parse_header(line: str) -> tuple[str, str | None] | None:
    """Read the first line of a processed module.

    Args:
        line (str): The line.

    Returns:
        tuple[str, str | None] | None: The `x.y` of the API and the key (`None` if the line has none), or `None` if
            it is not the line of a processed module.
    """
    if not line.startswith(HEADER):
        return None
    fields = dict(item.partition("=")[::2] for item in line[len(HEADER):].split())
    if "api" not in fields:
        return None
    return fields["api"], fields.get("key")


def api_compatible(module_api: str, current: str | None = None) -> bool:
    """Tell whether a module processed with an API version works with the one of this OMP4Py.

    The `x` has to be the same and the `y` of OMP4Py has to be equal or greater than the one of the module.

    Args:
        module_api (str): `x.y` of the processed module.
        current (str | None): `x.y` of this OMP4Py (by default `omp4py.__api_version__`).

    Returns:
        bool: `True` if the module can be used.
    """
    if current is None:
        from omp4py import __api_version__ as current  # noqa: PLC0415 (the package imports this module)

    try:
        major, minor = (int(part) for part in module_api.split("."))
        current_major, current_minor = (int(part) for part in current.split("."))
    except ValueError:
        return False
    return major == current_major and current_minor >= minor
