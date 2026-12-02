"""Helpers of the tests of `usage/`: write files and run a program that uses `omp` in a process of its own.

The forms of `omp` that the user guide describes (`omp(pkg=...)`, `omp(extension=...)`, `omp(py=...)`, `omp(...)` with
defaults) change global state of the preprocessor: the registered packages and extensions, the options of the `omp`
object. A new Python for each program keeps that state out of the other tests, and it is how the user runs it. The
cache is a directory of the test, so nothing is left in the home of the user.
"""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

__all__ = ["python", "write"]


def write(path: Path, source: str) -> Path:
    """Write `source` (dedented) in `path`, creating the folders that it needs, and return the path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(source).strip() + "\n", encoding="utf-8")
    return path


def python(
    directory: Path,
    code: str | None = None,
    script: str | None = None,
    cache: bool = False,
    check: bool = True,
    **env: str,
) -> subprocess.CompletedProcess[str]:
    """Run Python code (or a file of `directory`) with `directory` as the working directory and in the path.

    Args:
        directory: Directory of the test.
        code: Source of the program, which is written to `program.py`.
        script: Name of a file of `directory` to run instead of `code`.
        cache: Whether the cache of OMP4Py is used (by default it is ignored).
        check: Whether a program that fails makes the test fail.
        **env: Environment variables to add.

    Returns:
        subprocess.CompletedProcess[str]: The finished process, with its output as text.
    """
    environment = os.environ.copy()
    environment["OMP4PY_CACHE_DIR"] = str(directory / "cache")
    environment["OMP4PY_IGNORE_CACHE"] = "0" if cache else "1"
    environment["PYTHONPATH"] = os.pathsep.join(filter(None, [str(directory), environment.get("PYTHONPATH")]))
    environment.pop("PYTHONDONTWRITEBYTECODE", None)  # the cache of bytecode is part of what is tested
    environment.update(env)
    path = directory / script if script else write(directory / "program.py", code or "")
    result = subprocess.run(  # noqa: S603
        [sys.executable, str(path)], cwd=directory, env=environment, capture_output=True, text=True, timeout=120,
        check=False,
    )
    if check and result.returncode != 0:
        msg = f"the program failed ({result.returncode}):\n{result.stderr}"
        raise AssertionError(msg)
    return result
