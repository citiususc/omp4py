"""`omp(pkg=__package__)`, without compiling.

The call is made in the `__init__.py` of a package. It processes nothing at once: it installs an import hook, and every
module of the package is transformed when it is imported, with no decorators. The results are kept in an `__omp__`
folder next to the modules, and the options of the call apply to every module.
"""

import textwrap

import pytest

from test.usage.helpers import python, write

pytestmark = pytest.mark.timeout(120)

INIT = "from omp4py import omp\n\nomp(pkg=__package__{options})\n"

KERNELS = """
from omp4py import *


def count(n):
    total = 0
    with omp("parallel for reduction(+:total) num_threads(3)"):
        for i in range(n):
            total += 1
    return total


def team():
    sizes = []
    with omp("parallel num_threads(3)"):
        with omp("single"):
            sizes.append(omp_get_num_threads())
    return sizes[0]
"""


def make_package(tmp_path, name="pkg", options="", modules=None):
    package = tmp_path / name
    package.mkdir()
    (package / "__init__.py").write_text(INIT.format(options=options), encoding="utf-8")
    for module, source in (modules or {"kernels": KERNELS}).items():
        (package / f"{module}.py").write_text(textwrap.dedent(source).strip() + "\n", encoding="utf-8")
    return package


def test_a_package_with_a_kernel_module_is_used_with_a_plain_import(tmp_path):
    """The use of the user guide: a package that declares itself, a module with directives and a script."""
    kernels = """
        from omp4py import *


        def count_evens(n):
            total = 0
            with omp("parallel for reduction(+:total) num_threads(2)"):
                for i in range(n):
                    if i % 2 == 0:
                        total += 1
            return total
    """
    package = make_package(tmp_path, "mypkg", modules={"kernels": kernels})
    write(tmp_path / "main.py", "import mypkg.kernels\nprint(mypkg.kernels.count_evens(1000))")
    assert python(tmp_path, script="main.py").stdout.split() == ["500"]
    assert (package / "__omp__" / "kernels.py").is_file()


def test_the_modules_of_the_package_are_processed_when_they_are_imported(tmp_path):
    """No decorator is needed: the directives of the module run in parallel after the plain `import`."""
    make_package(tmp_path)
    assert python(tmp_path, "import pkg.kernels as k\nprint(k.count(10), k.team())").stdout.split() == ["10", "3"]


def test_the_results_go_to_the_omp_folder_next_to_the_modules(tmp_path):
    """The transformed source and its bytecode are in `__omp__`, and the normal `__pycache__` is left untouched."""
    package = make_package(tmp_path)
    python(tmp_path, "import pkg.kernels")
    generated = package / "__omp__"
    assert (generated / "kernels.py").is_file()
    assert "with omp(" not in (generated / "kernels.py").read_text(encoding="utf-8")
    assert list((generated / "__pycache__").glob("kernels*.pyc"))
    assert not list((package / "__pycache__").glob("kernels*.pyc"))


def test_the_processed_module_is_reused_when_it_is_up_to_date(tmp_path):
    """A second run loads the module of `__omp__` instead of transforming it again."""
    package = make_package(tmp_path)
    python(tmp_path, "import pkg.kernels", cache=True)
    generated = package / "__omp__" / "kernels.py"
    stamp = generated.stat().st_mtime_ns
    assert python(tmp_path, "import pkg.kernels as k\nprint(k.count(5))", cache=True).stdout.split() == ["5"]
    assert generated.stat().st_mtime_ns == stamp


def test_the_options_of_the_call_apply_to_every_module(tmp_path):
    """`alias` is an option of the call, so all the modules of the package write their directives with it."""
    modules = {
        "first": "from omp4py import *\n\ndef f():\n    with fast('parallel'):\n        pass\n    return 1",
        "second": "from omp4py import *\n\ndef g():\n    with fast('parallel'):\n        pass\n    return 2",
    }
    make_package(tmp_path, options=', alias="fast"', modules=modules)
    out = python(tmp_path, "import pkg.first as a, pkg.second as b\nprint(a.f(), b.g())").stdout.split()
    assert out == ["1", "2"]


def test_a_directive_can_be_written_at_the_top_of_a_module(tmp_path):
    """`threadprivate` is outside any function in C: only in package mode it can also be written at module level."""
    state = """
        from omp4py import *

        counter = 0
        omp("threadprivate(counter)")


        def bump():
            global counter
            with omp("parallel num_threads(3)"):
                counter += 1
            return counter
    """
    make_package(tmp_path, modules={"state": state})
    assert python(tmp_path, "import pkg.state as s\nprint(s.bump(), s.bump())").stdout.split() == ["1", "2"]


def test_a_module_that_was_imported_before_the_call_is_not_processed(tmp_path):
    """`omp(pkg=...)` has to come first: the modules that were already imported are not processed afterwards."""
    package = tmp_path / "late"
    package.mkdir()
    (package / "kernels.py").write_text(textwrap.dedent(KERNELS).strip() + "\n", encoding="utf-8")
    (package / "__init__.py").write_text(
        "from . import kernels\nfrom omp4py import omp\n\nomp(pkg=__package__)\n", encoding="utf-8"
    )
    assert python(tmp_path, "import late\nprint(late.kernels.team())").stdout.split() == ["1"]
    assert not (package / "__omp__").exists()


def test_a_subpackage_declares_itself_and_the_package_does_not_enter_it(tmp_path):
    """The package processes its own modules, not the subpackages: each one calls `omp(pkg=...)` in its `__init__`."""
    package = make_package(tmp_path)
    sub = package / "inner"
    write(sub / "__init__.py", INIT.format(options=""))
    write(sub / "deep.py", KERNELS)
    assert python(tmp_path, "import pkg.inner.deep as d\nprint(d.team())").stdout.split() == ["3"]
    assert (sub / "__omp__" / "deep.py").is_file()
    assert not (package / "__omp__" / "inner").exists()
    assert not (package / "__omp__" / "__init__.py").exists()


def test_a_subpackage_that_does_not_declare_itself_is_left_alone(tmp_path):
    """Without its own `omp(pkg=...)` the modules of a subpackage run unprocessed, as any other Python module."""
    package = make_package(tmp_path)
    write(package / "inner" / "__init__.py", "")
    write(package / "inner" / "deep.py", KERNELS)
    assert python(tmp_path, "import pkg.inner.deep as d\nprint(d.team())").stdout.split() == ["1"]
    assert not (package / "inner" / "__omp__").exists()


def test_a_folder_that_cannot_be_written_does_not_stop_the_import(tmp_path):
    """Installed as root the `__omp__` folder cannot be written: the module is transformed in memory and it runs."""
    package = make_package(tmp_path)
    (package / "__omp__").write_text("not a folder, so nothing can be written in it", encoding="utf-8")
    assert python(tmp_path, "import pkg.kernels as k\nprint(k.count(6), k.team())", cache=True).stdout.split() == [
        "6", "3",
    ]
    assert (package / "__omp__").is_file()


def test_an_old_file_that_cannot_be_replaced_is_not_the_one_that_runs(tmp_path):
    """If `__omp__/kernels.py` is out of date and read-only, the module that runs is the one of the current source."""
    package = make_package(tmp_path)
    python(tmp_path, "import pkg.kernels", cache=True)
    old = package / "__omp__" / "kernels.py"
    write(package / "kernels.py", KERNELS.replace("total += 1", "total += 5"))
    old.chmod(0o444)
    try:
        assert python(tmp_path, "import pkg.kernels as k\nprint(k.count(2))", cache=True).stdout.split() == ["10"]
    finally:
        old.chmod(0o644)


def test_a_source_with_accents_is_written_and_read_as_utf8(tmp_path):
    """The processed file is UTF-8, whatever the encoding of the system is, so the text of the module is not changed."""
    texts = "from omp4py import *\n\n\ndef word():\n    return 'año, café, 中文'"
    make_package(tmp_path, modules={"texts": texts})
    for _ in range(2):  # the first import writes the file, the second one loads it
        code = "import pkg.texts as t\nprint(t.word())"
        out = python(tmp_path, code, cache=True, PYTHONIOENCODING="utf-8")
        assert out.stdout.strip() == "año, café, 中文"


def test_a_function_cannot_be_decorated_in_a_module_of_a_package(tmp_path):
    """The whole module is processed, so `@omp` inside it is an error that says that the decorator is not needed."""
    make_package(tmp_path, modules={"decorated": """
        from omp4py import *

        @omp
        def f(n):
            with omp("parallel num_threads(2)"):
                pass
            return n
"""})
    code = """
        try:
            import pkg.decorated
        except SyntaxError as error:
            print("SyntaxError", error.msg)
    """
    out = python(tmp_path, code).stdout
    assert out.startswith("SyntaxError Functions and classes cannot be decorated with 'omp'")
    assert "whole module" in out


def test_the_file_that_the_loader_makes_has_the_key_of_the_source(tmp_path):
    """The loader processes at import, so it records the key of the source and options to know if it is current."""
    package = make_package(tmp_path)
    python(tmp_path, "import pkg.kernels")
    first = (package / "__omp__" / "kernels.py").read_text(encoding="utf-8").split("\n")[0]
    assert first.startswith("# omp4py: api=")
    assert " key=" in first


def test_a_source_that_changed_is_processed_again_by_the_loader(tmp_path):
    """The key of the new source is not the one of the file of `__omp__`: the module is processed again."""
    package = make_package(tmp_path)
    python(tmp_path, "import pkg.kernels", cache=True)
    stamp = (package / "__omp__" / "kernels.py").stat().st_mtime_ns
    write(package / "kernels.py", KERNELS.replace("total += 1", "total += 2"))
    assert python(tmp_path, "import pkg.kernels as k\nprint(k.count(5))", cache=True).stdout.split() == ["10"]
    assert (package / "__omp__" / "kernels.py").stat().st_mtime_ns != stamp


def test_other_options_are_processed_again_by_the_loader(tmp_path):
    """The options are part of the key: a file that the loader made with other options is not what the package asks."""
    package = make_package(tmp_path)
    python(tmp_path, "import pkg.kernels", cache=True)
    stamp = (package / "__omp__" / "kernels.py").stat().st_mtime_ns
    (package / "__init__.py").write_text(INIT.format(options=", modifiers={'cython_import': False}"), encoding="utf-8")
    assert python(tmp_path, "import pkg.kernels as k\nprint(k.count(4))", cache=True).stdout.split() == ["4"]
    assert (package / "__omp__" / "kernels.py").stat().st_mtime_ns != stamp


def test_the_loader_processes_again_a_file_for_another_api_if_it_has_the_source(tmp_path):
    """The loader made it and has the original, so there is no reason to fail: it is processed again."""
    package = make_package(tmp_path)
    python(tmp_path, "import pkg.kernels", cache=True)
    generated = package / "__omp__" / "kernels.py"
    stamp = generated.stat().st_mtime_ns
    text = generated.read_text(encoding="utf-8")
    generated.write_text(text.replace("api=", "api=9.", 1), encoding="utf-8")
    assert python(tmp_path, "import pkg.kernels as k\nprint(k.count(3))", cache=True).stdout.split() == ["3"]
    assert generated.stat().st_mtime_ns != stamp

