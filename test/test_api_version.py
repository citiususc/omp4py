"""The version of the API of the processed modules (`omp4py.__api_version__`) and the header that records it.

A package that was processed at build time must keep working with other versions of OMP4Py, so what it needs is not
the exact version but an API `x.y`: the same `x`, and an `y` that is equal or greater in the OMP4Py that imports it.
"""

import pytest

import omp4py
from omp4py.core.options import Options
from omp4py.core.preprocessor.header import api_compatible, make_header, parse_header, source_key


@pytest.mark.parametrize(
    ("module", "current", "expected"),
    [
        ("1.0", "1.0", True),
        ("1.0", "1.3", True),
        ("1.3", "1.3", True),
        ("1.4", "1.3", False),
        ("1.0", "2.0", False),
        ("2.0", "1.9", False),
        ("2.1", "2.1", True),
    ],
)
def test_the_same_major_and_an_equal_or_greater_minor_are_compatible(module, current, expected):
    """OMP4Py can use a module of its own `x` made with an `y` that is not greater than its own."""
    assert api_compatible(module, current) is expected


@pytest.mark.parametrize("module", ["", "1", "1.x", "a.b", "1.0.0"])
def test_a_version_that_is_not_x_dot_y_is_not_compatible(module):
    """A header that cannot be understood is not trusted: the module is processed again."""
    assert not api_compatible(module, "1.0")


def test_the_api_version_is_x_dot_y():
    """`__api_version__` has the form that the comparison reads."""
    assert api_compatible(omp4py.__api_version__)


def test_the_header_of_a_build_has_only_the_api():
    """A package that was built will not change, so its first line has no key and nothing is compared."""
    line = make_header("x = 1", Options(), key=False)
    assert line == f"# omp4py: api={omp4py.__api_version__}"
    assert parse_header(line) == (omp4py.__api_version__, None)


def test_the_header_has_the_api_and_the_key_and_it_is_read_back():
    """The first line of a processed module records the API it was made with and the key of its source."""
    line = make_header("x = 1", Options())
    assert parse_header(line) == (omp4py.__api_version__, source_key("x = 1", Options()))


@pytest.mark.parametrize("line", ["", "import os", "# omp4py: key=abc", "# omp4py: ", "# another comment"])
def test_a_line_that_is_not_a_header_is_not_read(line):
    """A file without a header (from an older OMP4Py, or edited) is not taken for a processed module."""
    assert parse_header(line) is None


def test_the_key_does_not_depend_on_the_version_of_omp4py(monkeypatch):
    """Another `__version__` gives the same key, so a package does not need the version that processed it."""
    before = source_key("x = 1", Options())
    monkeypatch.setattr(omp4py, "__version__", "99.0")
    assert source_key("x = 1", Options()) == before


def test_the_key_depends_on_the_source_and_on_the_options():
    """A different source, or options that change the generated code, give another key."""
    base = source_key("x = 1", Options())
    assert source_key("x = 2", Options()) != base
    assert source_key("x = 1", Options(alias="fast")) != base
    assert source_key("x = 1", Options(modifiers={"cython_import": True})) != base
