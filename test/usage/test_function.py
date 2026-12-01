"""`omp` as a decorator of functions and classes, without compiling.

The decorator runs when the function is defined, replaces it with the transformed one, and keeps the result in the
cache. The forms are `@omp`, `@omp` on a class, `omp(function)`, and decorators with defaults (`omp(alias=...)`).
"""

import pytest

from test.usage.helpers import python

pytestmark = pytest.mark.timeout(120)


def test_a_function_and_a_class_are_decorated(tmp_path):
    """`@omp` on a function and `@omp` on a class (all its methods) process the directives that they contain."""
    code = """
        from omp4py import omp

        @omp
        def total(n):
            s = 0
            with omp("parallel for reduction(+:s) num_threads(2)"):
                for i in range(n):
                    s += i
            return s

        @omp
        class Solver:
            def __init__(self, n):
                self.n = n

            def run(self):
                s = 0
                with omp("parallel for reduction(+:s) num_threads(2)"):
                    for i in range(self.n):
                        s += i
                return s

        print(total(10), Solver(10).run())
    """
    assert python(tmp_path, code).stdout.split() == ["45", "45"]


def test_a_decorator_with_another_name_needs_its_alias(tmp_path):
    """`fast = omp(alias="fast")` recognises the directives that are written as `fast(...)`."""
    code = """
        from omp4py import omp

        fast = omp(alias="fast", compile=False)

        @fast
        def kernel(n):
            total = 0
            with fast("parallel for reduction(+:total) num_threads(2)"):
                for i in range(n):
                    total += i
            return total

        print(kernel(10))
    """
    assert python(tmp_path, code).stdout.split() == ["45"]


def test_without_the_alias_the_directive_is_not_processed(tmp_path):
    """`fast(...)` is an ordinary call if `fast` was not created with `alias="fast"`: it returns an empty context."""
    code = """
        from omp4py import omp, omp_get_num_threads

        fast = omp

        @omp
        def f(n):
            with fast("parallel num_threads(3)"):
                return omp_get_num_threads()

        print(f(1))
    """
    assert python(tmp_path, code).stdout.split() == ["1"]


def test_the_defaults_of_a_decorator_can_be_added_to_in_each_use(tmp_path):
    """`omp(**options)` is a decorator that remembers its options, and each use may add or override some."""
    code = """
        from omp4py import omp

        fast = omp(alias="fast", ignore_cache=True)

        @fast
        def one(n):
            total = 0
            with fast("parallel for reduction(+:total) num_threads(2)"):
                for i in range(n):
                    total += i
            return total

        @fast(ignore_cache=False)
        def two(n):
            total = 0
            with fast("parallel for reduction(+:total) num_threads(3)"):
                for i in range(n):
                    total += i
            return total

        print(one(10), two(10))
    """
    assert python(tmp_path, code).stdout.split() == ["45", "45"]


def test_args_append_merges_the_collections_with_the_defaults(tmp_path):
    """With `args_append=True` the lists and dicts are merged with the defaults instead of replacing them."""
    code = """
        from omp4py import omp

        base = omp(alias="merged", modifiers={"strip_asserts": False})
        merged = base(modifiers={"other": False}, args_append=True)

        @merged
        def f():
            with merged("parallel num_threads(2)"):
                pass
            return 1

        print(f())
    """
    assert python(tmp_path, code).stdout.split() == ["1"]


def test_several_decorators_with_different_aliases_live_together(tmp_path):
    """Different names allow different configurations in one program, each one with its own alias."""
    code = """
        from omp4py import omp

        fast = omp(alias="fast")
        slow = omp(alias="slow")

        @fast
        def a(n):
            total = 0
            with fast("parallel for reduction(+:total) num_threads(2)"):
                for i in range(n):
                    total += i
            return total

        @slow
        def b(n):
            total = 0
            with slow("parallel for reduction(+:total) num_threads(3)"):
                for i in range(n):
                    total += 2 * i
            return total

        print(a(10), b(10))
    """
    assert python(tmp_path, code).stdout.split() == ["45", "90"]


def test_a_lambda_cannot_be_processed(tmp_path):
    """The decorator needs a named definition: a lambda is rejected with an error that says so."""
    code = """
        from omp4py import omp

        try:
            omp(lambda n: n)
        except ValueError as error:
            print("ValueError", error)
    """
    assert python(tmp_path, code).stdout.startswith("ValueError invalid function")


def test_a_function_without_source_cannot_be_processed(tmp_path):
    """The source of the function is read to find the directives, so one made with `exec` raises `OSError`."""
    code = """
        from omp4py import omp

        namespace = {}
        exec("def f():\\n    return 1\\n", namespace)
        try:
            omp(namespace["f"])
        except OSError as error:
            print("OSError", error)
    """
    assert python(tmp_path, code).stdout.startswith("OSError")


def test_omp_has_to_be_the_innermost_decorator(tmp_path):
    """With other decorators `@omp` goes closest to `def` and they are applied once; in another order it is an error."""
    code = """
        import functools
        from omp4py import omp

        def twice(f):
            @functools.wraps(f)
            def wrapper(*args):
                return 2 * f(*args)
            return wrapper

        @twice
        @omp
        def good(n):
            total = 0
            with omp("parallel for reduction(+:total) num_threads(2)"):
                for i in range(n):
                    total += i
            return total

        print(good(10))

        def tag(f):
            return f

        try:
            @omp
            @tag
            def bad(n):
                return n
        except Exception as error:
            print(type(error).__name__, error)
    """
    lines = python(tmp_path, code).stdout.splitlines()
    assert lines[0] == "90"
    assert "Invalid decorator order" in lines[1]


def test_the_methods_of_a_decorated_class_are_processed(tmp_path):
    """`@omp` on a class processes all its methods, also the ones that are static or class methods."""
    code = """
        from omp4py import omp

        @omp
        class Counter:
            @staticmethod
            def count(n):
                total = 0
                with omp("parallel for reduction(+:total) num_threads(2)"):
                    for i in range(n):
                        total += 1
                return total

            def double(self, n):
                total = 0
                with omp("parallel for reduction(+:total) num_threads(2)"):
                    for i in range(n):
                        total += 2
                return total

        print(Counter.count(7), Counter().double(7))
    """
    assert python(tmp_path, code).stdout.split() == ["7", "14"]


def test_the_transformed_code_is_cached_and_reused(tmp_path):
    """The first run writes the transformed function in the cache and the second one loads it without writing."""
    code = """
        from omp4py import omp

        @omp
        def f(n):
            total = 0
            with omp("parallel for reduction(+:total) num_threads(2)"):
                for i in range(n):
                    total += i
            return total

        print(f(10))
    """
    assert python(tmp_path, code, cache=True).stdout.split() == ["45"]
    cached = sorted((tmp_path / "cache").glob("*.py"))
    assert cached
    stamps = [path.stat().st_mtime_ns for path in cached]
    assert python(tmp_path, code, cache=True).stdout.split() == ["45"]
    assert [path.stat().st_mtime_ns for path in cached] == stamps


def test_ignore_cache_transforms_again(tmp_path):
    """`ignore_cache=True` regenerates the cached code even if it is there."""
    code = """
        from omp4py import omp

        @omp(ignore_cache=True)
        def f(n):
            with omp("parallel num_threads(2)"):
                pass
            return n

        print(f(3))
    """
    python(tmp_path, code, cache=True)
    cached = sorted((tmp_path / "cache").glob("*.py"))
    first = [path.stat().st_mtime_ns for path in cached]
    assert python(tmp_path, code, cache=True).stdout.split() == ["3"]
    assert [path.stat().st_mtime_ns for path in cached] != first


def test_a_decorator_whose_name_is_not_its_alias_fails_with_a_clear_message(tmp_path):
    """Without the alias the decorator would not be removed from the processed function and `omp` would call itself."""
    code = """
        from omp4py import omp

        fast = omp(alias="other")

        try:
            @fast
            def f(n):
                return n
        except SyntaxError as error:
            print("SyntaxError", error.msg)
    """
    out = python(tmp_path, code).stdout
    assert out.startswith("SyntaxError The closest decorator to the definition is not 'other'")
    assert "omp(alias=" in out


def test_a_function_inside_a_decorated_one_cannot_be_decorated(tmp_path):
    """The decorated function already processes everything that it contains, so a decorator inside it is an error."""
    code = """
        from omp4py import omp

        try:
            @omp
            def outer(n):
                @omp
                def inner(m):
                    return m
                return inner(n)
        except SyntaxError as error:
            print("SyntaxError", error.msg)
    """
    out = python(tmp_path, code).stdout
    assert out.startswith("SyntaxError A function or class inside a decorated one cannot be decorated with 'omp'")


def test_the_decorators_of_a_nested_function_are_not_touched(tmp_path):
    """Only the definition that `omp` decorates is checked: a nested function keeps its own decorators."""
    code = """
        import functools
        from omp4py import omp

        def twice(f):
            @functools.wraps(f)
            def wrapper(*args):
                return 2 * f(*args)
            return wrapper

        @omp
        def outer(n):
            @twice
            def inner(m):
                return m
            return inner(n)

        print(outer(21))
    """
    assert python(tmp_path, code).stdout.split() == ["42"]


def test_a_function_inside_another_one_cannot_be_decorated(tmp_path):
    """The outer function is the one to decorate: the decorator of a function that is inside another one is an error."""
    code = """
        from omp4py import omp

        def outer():
            @omp
            def inner(n):
                return n
            return inner

        try:
            outer()
        except SyntaxError as error:
            print("SyntaxError", error.msg)
    """
    out = python(tmp_path, code).stdout
    assert out.startswith("SyntaxError 'omp' cannot decorate a function that is inside another one or a method")
    assert "decorate the outer function, or the class" in out


def test_a_method_cannot_be_decorated(tmp_path):
    """A method is processed with its class, so the class is the one to decorate."""
    code = """
        from omp4py import omp

        try:
            class Solver:
                @omp
                def run(self):
                    return 1
        except SyntaxError as error:
            print("SyntaxError", error.msg)
    """
    assert python(tmp_path, code).stdout.startswith("SyntaxError 'omp' cannot decorate a function that is inside")
