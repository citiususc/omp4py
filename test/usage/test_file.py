"""`omp(py="file.py")`: preprocess a file at build time.

It is meant for `setup.py`, the way `cythonize(...)` is used: the transformed module is written in the `__omp__` folder
next to the file and the call returns its path. A package that was processed this way is still imported through its
package loader.
"""

import pytest

from test.usage.helpers import python, write

pytestmark = pytest.mark.timeout(120)

KERNELS = """
from omp4py import *


def count(n):
    total = 0
    with omp("parallel for reduction(+:total) num_threads(3)"):
        for i in range(n):
            total += 1
    return total
"""


def test_the_call_returns_the_path_of_the_processed_file(tmp_path):
    """The result is written in `__omp__`, next to the file, and its path is what the call returns."""
    write(tmp_path / "mypkg" / "kernels.py", KERNELS)
    out = python(tmp_path, """
        from omp4py import omp

        print(omp(py="mypkg/kernels.py", compile=False))
    """).stdout.strip()
    expected = tmp_path / "mypkg" / "__omp__" / "kernels.py"
    assert expected.is_file()
    assert out.replace("\\", "/").endswith("mypkg/__omp__/kernels.py")


def test_the_processed_file_has_the_directives_transformed(tmp_path):
    """The file that is generated has no `with omp(...)` left: it calls the runtime."""
    write(tmp_path / "mypkg" / "kernels.py", KERNELS)
    python(tmp_path, "from omp4py import omp\nomp(py='mypkg/kernels.py')")
    generated = (tmp_path / "mypkg" / "__omp__" / "kernels.py").read_text(encoding="utf-8")
    assert "with omp(" not in generated
    assert "_omp." in generated
    assert (tmp_path / "mypkg" / "kernels.py").read_text(encoding="utf-8").count("with omp(") == 1  # original untouched


def test_the_processed_file_runs(tmp_path):
    """The generated module is a normal Python module: loaded from its path it gives the result of the original."""
    write(tmp_path / "mypkg" / "kernels.py", KERNELS)
    code = """
        import importlib.util
        from omp4py import omp

        path = omp(py="mypkg/kernels.py")
        spec = importlib.util.spec_from_file_location("kernels_generated", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        print(module.count(12))
    """
    assert python(tmp_path, code).stdout.split() == ["12"]


def test_the_arguments_are_the_ones_of_the_other_forms(tmp_path):
    """`alias` (and the rest of the options of `omp`) decides how the file is processed."""
    write(tmp_path / "mypkg" / "fast.py", """
        from omp4py import *

        def f():
            with fast("parallel num_threads(2)"):
                pass
    """)
    python(tmp_path, "from omp4py import omp\nomp(py='mypkg/fast.py', alias='fast')")
    generated = (tmp_path / "mypkg" / "__omp__" / "fast.py").read_text(encoding="utf-8")
    assert "with fast(" not in generated
    assert "_omp." in generated


def test_every_module_of_a_package_is_processed_in_a_setup_script(tmp_path):
    """The use of the documentation: a loop of `omp(py=...)` calls in `setup.py`, one for every module."""
    write(tmp_path / "mypkg" / "__init__.py", "")
    write(tmp_path / "mypkg" / "one.py", KERNELS)
    write(tmp_path / "mypkg" / "two.py", KERNELS)
    code = """
        from pathlib import Path
        from omp4py import omp

        for module in Path("mypkg").glob("*.py"):
            if module.name != "__init__.py":
                omp(py=str(module))
    """
    python(tmp_path, code)
    assert sorted(path.name for path in (tmp_path / "mypkg" / "__omp__").glob("*.py")) == ["one.py", "two.py"]


PACKAGE = "from omp4py import omp\n\nomp(pkg=__package__)\n"


def stamp(tmp_path):
    return (tmp_path / "mypkg" / "__omp__" / "kernels.py").stat().st_mtime_ns


def build(tmp_path, options=""):
    """What a `setup.py` does: process the module before the package is created."""
    write(tmp_path / "mypkg" / "__init__.py", PACKAGE)
    write(tmp_path / "mypkg" / "kernels.py", KERNELS)
    python(tmp_path, f"from omp4py import omp\nomp(py='mypkg/kernels.py'{options})", cache=True)


def test_a_package_that_was_processed_at_build_time_is_imported_from_the_omp_folder(tmp_path):
    """The package declares itself with `omp(pkg=...)`, so its modules are looked up in `__omp__`: no transformation."""
    build(tmp_path)
    before = stamp(tmp_path)
    assert python(tmp_path, "import mypkg.kernels as k\nprint(k.count(8))", cache=True).stdout.split() == ["8"]
    assert stamp(tmp_path) == before


def test_the_bytecode_that_pip_writes_at_install_is_the_one_that_is_used(tmp_path):
    """pip compiles every `.py` of the package: the bytecode of `__omp__/kernels.py` is valid, as a normal module."""
    build(tmp_path)
    python(tmp_path, "import compileall\ncompileall.compile_dir('mypkg', quiet=1)", cache=True)
    before = stamp(tmp_path)
    assert list((tmp_path / "mypkg" / "__omp__" / "__pycache__").glob("kernels*.pyc"))
    assert python(tmp_path, "import mypkg.kernels as k\nprint(k.count(9))", cache=True).stdout.split() == ["9"]
    assert stamp(tmp_path) == before


def test_a_package_can_be_distributed_without_the_original_sources(tmp_path):
    """Only `__omp__/kernels.py` is needed to import the module of a package that declares itself with `omp(pkg=)`."""
    build(tmp_path)
    (tmp_path / "mypkg" / "kernels.py").unlink()
    assert python(tmp_path, "import mypkg.kernels as k\nprint(k.count(6))", cache=True).stdout.split() == ["6"]


def test_the_file_that_the_build_makes_has_no_key(tmp_path):
    """Only the API is in its first line: a package that was built will not change, so there is nothing to compare."""
    build(tmp_path)
    first = (tmp_path / "mypkg" / "__omp__" / "kernels.py").read_text(encoding="utf-8").split("\n")[0]
    assert first.startswith("# omp4py: api=")
    assert "key=" not in first


def test_a_package_that_was_built_is_used_whatever_the_source_or_the_options_are(tmp_path):
    """The file of the build is trusted, so a different source or different options do not process it again."""
    build(tmp_path, ", modifiers={'cython_import': False}")
    write(tmp_path / "mypkg" / "kernels.py", KERNELS.replace("total += 1", "total += 2"))
    before = stamp(tmp_path)
    assert python(tmp_path, "import mypkg.kernels as k\nprint(k.count(5))", cache=True).stdout.split() == ["5"]
    assert stamp(tmp_path) == before


def set_api(tmp_path, api):
    """Change the API that the processed file says that it was made with."""
    path = tmp_path / "mypkg" / "__omp__" / "kernels.py"
    lines = path.read_text(encoding="utf-8").split("\n")
    lines[0] = f"# omp4py: api={api}"
    path.write_text("\n".join(lines), encoding="utf-8")


def test_another_version_of_omp4py_uses_the_package_that_was_processed(tmp_path):
    """The version of OMP4Py is not part of what a package needs, only the API: a new release does not rebuild."""
    build(tmp_path)
    before = stamp(tmp_path)
    code = "import omp4py\nomp4py.__version__ = '99.0'\nimport mypkg.kernels as k\nprint(k.count(3))"
    assert python(tmp_path, code, cache=True).stdout.split() == ["3"]
    assert stamp(tmp_path) == before


def test_a_module_processed_with_an_older_minor_of_the_api_is_used(tmp_path):
    """Same `x` and an `y` that is not greater than the one of OMP4Py: it is used as it is."""
    build(tmp_path)
    set_api(tmp_path, "1.0")
    before = stamp(tmp_path)
    assert python(tmp_path, "import mypkg.kernels as k\nprint(k.count(3))", cache=True).stdout.split() == ["3"]
    assert stamp(tmp_path) == before


@pytest.mark.parametrize("api", ["1.99", "2.0", "0.9", "x"])
def test_a_module_that_was_built_for_another_api_is_an_error(tmp_path, api):
    """A greater `y`, another `x` or a header that cannot be read: the import fails and says the API, as the original
    is not processed again (the package was built, and OMP4Py is not the one that it needs)."""
    build(tmp_path)
    set_api(tmp_path, api)
    code = """
        try:
            import mypkg.kernels
        except ImportError as error:
            print("ImportError", error)
    """
    out = python(tmp_path, code, cache=True).stdout
    assert out.startswith(f"ImportError mypkg.kernels was processed for the API {api} of OMP4Py")


def test_a_package_without_sources_that_needs_another_api_says_so(tmp_path):
    """Nothing can be processed again, so the import fails with a message that tells the API instead of misbehaving."""
    build(tmp_path)
    (tmp_path / "mypkg" / "kernels.py").unlink()
    set_api(tmp_path, "2.0")
    code = """
        try:
            import mypkg.kernels
        except ImportError as error:
            print("ImportError", error)
    """
    out = python(tmp_path, code, cache=True).stdout
    assert out.startswith("ImportError mypkg.kernels was processed for the API 2.0")


def test_the_package_runs_the_same_from_the_omp_folder_than_when_it_is_transformed_at_import(tmp_path):
    """Both ways give the result of the original code: a build is an optimisation, not another behaviour."""
    write(tmp_path / "mypkg" / "__init__.py", PACKAGE)
    write(tmp_path / "mypkg" / "kernels.py", KERNELS)
    at_import = python(tmp_path, "import mypkg.kernels as k\nprint(k.count(7))", cache=True).stdout
    build(tmp_path)
    assert python(tmp_path, "import mypkg.kernels as k\nprint(k.count(7))", cache=True).stdout == at_import


def test_the_build_fails_if_the_processed_file_cannot_be_written(tmp_path):
    """At build time the file is the goal, so `omp(py=...)` raises instead of leaving nothing."""
    write(tmp_path / "mypkg" / "kernels.py", KERNELS)
    (tmp_path / "mypkg" / "__omp__").write_text("not a folder", encoding="utf-8")
    code = """
        from omp4py import omp

        try:
            omp(py="mypkg/kernels.py")
        except OSError as error:
            print("OSError", error)
    """
    assert python(tmp_path, code).stdout.startswith("OSError cannot write the processed file")


def test_a_function_cannot_be_decorated_in_a_file_that_is_processed(tmp_path):
    """`omp(py=...)` processes the whole file, so `@omp` in it is an error, not a second processing."""
    write(tmp_path / "mypkg" / "decorated.py", """
        from omp4py import *

        @omp
        def f(n):
            with omp("parallel num_threads(2)"):
                pass
            return n
""")
    code = """
        from omp4py import omp

        try:
            omp(py="mypkg/decorated.py")
        except SyntaxError as error:
            print("SyntaxError", error.msg)
    """
    assert python(tmp_path, code).stdout.startswith("SyntaxError Functions and classes cannot be decorated")

