"""Extensions: `omp(extension="name")`, with a subparser, a device and a modifier written for these tests.

An extension is a module that adds a subparser (a new directive), a device (another transformation) or a modifier (an
AST change). The user registers it by name; it is imported later, the first time the preprocessor runs, and only once.
"""

import pytest

from test.usage.helpers import python, write

pytestmark = pytest.mark.timeout(120)

GREET = """
    import ast
    from dataclasses import dataclass

    from omp4py.core.ext import StructuredBlock, add_parser, omp_construct
    from omp4py.core.parser import Construct, Directive, Name, Span
    from omp4py.core.preprocessor.transformers.context import Context


    @dataclass
    class Greet(Construct):
        word: str = ""


    @add_parser("greet")
    def parse_greet(code: str, span: Span, filename: str) -> Directive:
        return Directive(span, code, [Greet(span, Name(span, "greet"), word=code.strip())])


    @omp_construct.register
    def _(ctr: Greet, block: StructuredBlock | None, ctx: Context) -> list[ast.stmt]:
        node = ast.Expr(ast.Call(ast.Name("print"), [ast.Constant(f"hello, {ctr.word}")], []))
        return [ast.fix_missing_locations(ctr.span.to_ast(node))]
"""

TRACE = """
    import ast
    from dataclasses import dataclass

    from omp4py.core.ext import StructuredBlock, add_parser, omp_construct
    from omp4py.core.parser import Construct, Directive, Name, Span
    from omp4py.core.preprocessor.transformers.context import Context


    @dataclass
    class Trace(Construct):
        label: str = ""


    @add_parser("trace")
    def parse_trace(code: str, span: Span, filename: str) -> Directive:
        return Directive(span, code, [Trace(span, Name(span, "trace"), label=code.strip())])


    @omp_construct.register
    def _(ctr: Trace, block: StructuredBlock | None, ctx: Context) -> list[ast.stmt]:
        def say(text):
            node = ast.Expr(ast.Call(ast.Name("print"), [ast.Constant(text)], []))
            return ast.fix_missing_locations(ctr.span.to_ast(node))

        return [say(f"[trace] enter {ctr.label}"), block, say(f"[trace] exit {ctr.label}")]
"""

LOUD = """
    import ast

    from omp4py.core.ext import StructuredBlock, add_device, omp_construct
    from omp4py.core.parser import Barrier, Construct
    from omp4py.core.preprocessor.transformers.context import Context


    @add_device("loud")
    def loud(ctr: Construct, block: StructuredBlock | None, ctx: Context) -> list[ast.stmt]:
        if isinstance(ctr, Barrier):
            say = ctr.span.to_ast(ast.parse("print('barrier reached')").body[0])
            return [ast.fix_missing_locations(say), *omp_construct(ctr, block, ctx)]
        return omp_construct(ctr, block, ctx)
"""

SERIAL = """
    import ast

    from omp4py.core.ext import StructuredBlock, add_device, omp_construct
    from omp4py.core.parser import Barrier, Construct, For, Parallel
    from omp4py.core.preprocessor.transformers.context import Context


    @add_device("serial")
    def serial(ctr: Construct, block: StructuredBlock | None, ctx: Context) -> list[ast.stmt]:
        match ctr:
            case Parallel() | For():
                return [block] if block is not None else []
            case Barrier():
                return []
            case _:
                return omp_construct(ctr, block, ctx)
"""

STATIC = """
    import ast

    from omp4py.core.ext import StructuredBlock, add_device, omp_construct
    from omp4py.core.parser import Construct, For
    from omp4py.core.preprocessor.transformers.context import Context


    @add_device("static")
    def static(ctr: Construct, block: StructuredBlock | None, ctx: Context) -> list[ast.stmt]:
        if isinstance(ctr, For):
            ctr.schedule = None
        return omp_construct(ctr, block, ctx)
"""

MODIFIERS = """
    import ast

    from omp4py.core.ext import Modifier, add_modifier


    @add_modifier
    class StripAsserts(Modifier, name="strip_asserts"):
        def visit_Assert(self, node):
            return None


    @add_modifier
    class Xrange(Modifier, name="xrange", requires=[]):
        def visit_Call(self, node):
            self.generic_visit(node)
            if isinstance(node.func, ast.Name) and node.func.id == "xrange":
                node.func.id = "range"
            return node
"""


def test_registering_does_not_import_the_extension(tmp_path):
    """`omp(extension=...)` only records the name: the module is imported when the preprocessor needs it."""
    write(tmp_path / "lazy_ext.py", "print('lazy_ext imported')")
    code = """
        import sys
        from omp4py import omp

        omp(extension="lazy_ext")
        print("registered", "lazy_ext" in sys.modules)

        @omp
        def f():
            return 1

        print("decorated", "lazy_ext" in sys.modules)
    """
    assert python(tmp_path, code).stdout.splitlines() == ["registered False", "lazy_ext imported", "decorated True"]


def test_the_extension_is_imported_only_once(tmp_path):
    """Many decorated functions load the extension once, however many times the preprocessor runs."""
    write(tmp_path / "once_ext.py", "print('imported')")
    code = """
        from omp4py import omp

        omp(extension="once_ext")

        @omp
        def a():
            return 1

        @omp
        def b():
            return 2

        print(a() + b())
    """
    assert python(tmp_path, code).stdout.split() == ["imported", "3"]


def test_an_extension_that_cannot_be_imported_fails_when_it_is_needed(tmp_path):
    """The name is not checked at registration: the error comes with the first function that is processed."""
    code = """
        from omp4py import omp

        omp(extension="no_such_extension_module")
        print("registered")

        try:
            @omp
            def f():
                return 1
        except ImportError as error:
            print("ImportError", error.name)
    """
    assert python(tmp_path, code).stdout.split() == ["registered", "ImportError", "no_such_extension_module"]


def test_a_subparser_adds_a_directive(tmp_path):
    """A new directive (`greet("world")`) is parsed by the extension and transformed into a `print`."""
    write(tmp_path / "greet_ext.py", GREET)
    code = """
        from omp4py import omp

        omp(extension="greet_ext")

        @omp(parsers=["greet"])
        def main():
            greet("world")
            greet("OMP4Py")

        main()
    """
    assert python(tmp_path, code).stdout.splitlines() == ["hello, world", "hello, OMP4Py"]


def test_a_subparser_can_take_a_block(tmp_path):
    """A directive over a `with` block (`trace`) wraps the block between two messages and keeps its value."""
    write(tmp_path / "trace_ext.py", TRACE)
    code = """
        from omp4py import omp

        omp(extension="trace_ext")

        @omp(parsers=["trace"])
        def work():
            with trace("compute"):
                total = sum(range(10))
            return total

        print(work())
    """
    assert python(tmp_path, code).stdout.splitlines() == ["[trace] enter compute", "[trace] exit compute", "45"]


def test_a_device_changes_one_transformation_and_delegates_the_rest(tmp_path):
    """A device that adds a message to `barrier` and delegates every other construct to the OpenMP transformation."""
    write(tmp_path / "loud_ext.py", LOUD)
    code = """
        from omp4py import omp

        omp(extension="loud_ext")

        @omp(device="loud")
        def run():
            with omp("parallel num_threads(2)"):
                with omp("single"):
                    print("one thread")
                omp("barrier")

        run()
    """
    lines = python(tmp_path, code).stdout.splitlines()
    assert lines.count("one thread") == 1
    assert "".join(lines).count("barrier reached") == 2  # two threads print at the same time: their lines may mix


def test_a_device_can_ignore_the_parallelism(tmp_path):
    """A device that removes `parallel` and `for` makes the code run in one thread and give the same result."""
    write(tmp_path / "serial_ext.py", SERIAL)
    code = """
        from omp4py import omp

        omp(extension="serial_ext")

        @omp(device="serial")
        def total(n):
            s = 0
            with omp("parallel for reduction(+:s) num_threads(4)"):
                for i in range(n):
                    s += i
            return s

        print(total(100))
    """
    assert python(tmp_path, code).stdout.split() == ["4950"]


def test_a_device_can_edit_a_construct_and_delegate(tmp_path):
    """A device that drops the `schedule` of a loop gives the static distribution, whatever the user asked for."""
    write(tmp_path / "static_ext.py", STATIC)
    code = """
        from omp4py import omp, omp_get_thread_num

        omp(extension="static_ext")

        @omp(device="static")
        def owners(n):
            owner = [-1] * n
            with omp("parallel for schedule(dynamic, 1) num_threads(2)"):
                for i in range(n):
                    owner[i] = omp_get_thread_num()
            return owner

        print(owners(6))
    """
    assert python(tmp_path, code).stdout.strip() == "[0, 0, 0, 1, 1, 1]"


def test_modifiers_change_the_code_before_or_after_the_transformation(tmp_path):
    """One modifier runs after the transformer and removes asserts; another runs before it and renames a call."""
    write(tmp_path / "modifier_ext.py", MODIFIERS)
    code = """
        from omp4py import omp

        omp(extension="modifier_ext")

        @omp(modifiers={"strip_asserts": True}, dump="stripped.py")
        def check(x):
            assert x > 0, "x must be positive"
            return x

        @omp(modifiers={"xrange": True})
        def squares(n):
            out = [0] * n
            with omp("parallel for num_threads(2)"):
                for i in xrange(n):
                    out[i] = i * i
            return out

        print(check(-5))
        print(squares(5))
    """
    assert python(tmp_path, code).stdout.splitlines() == ["-5", "[0, 1, 4, 9, 16]"]
    assert "assert" not in (tmp_path / "stripped.py").read_text(encoding="utf-8")


def test_an_extension_in_a_package_with_a_lazy_implementation(tmp_path):
    """`my_ext/__init__.py` registers `my_ext._impl`, which is only imported when a function is processed."""
    write(tmp_path / "my_ext" / "__init__.py", 'from omp4py import omp\n\nomp(extension="my_ext._impl")')
    write(tmp_path / "my_ext" / "_impl.py", """
        import ast

        from omp4py.core.ext import Modifier, add_modifier


        @add_modifier
        class Answer(Modifier, name="answer", requires=[]):
            def visit_Constant(self, node):
                return ast.copy_location(ast.Constant(42), node) if node.value == 41 else node
    """)
    code = """
        import sys
        import my_ext
        from omp4py import omp

        print("my_ext._impl" in sys.modules)

        @omp(modifiers={"answer": True})
        def answer():
            return 41

        print(answer(), "my_ext._impl" in sys.modules)
    """
    assert python(tmp_path, code).stdout.split() == ["False", "42", "True"]
