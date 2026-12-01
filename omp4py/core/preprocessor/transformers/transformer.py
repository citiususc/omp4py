"""AST-based OpenMP directive parsing and transformation for `omp4py`.

This module implements the core transformation pipeline of the `omp4py`
preprocessor. It performs a two-phase traversal of the Python AST to
identify, parse, and transform OpenMP-like directives into executable
runtime code.

In the first phase, directive expressions (e.g., `omp("parallel")`) are
located and parsed into structured representations using the parser.

In the second phase, the AST is transformed by applying registered
construct handlers to nodes associated with parsed directives. Each
construct is dispatched through the `construct` function, enabling
extensible transformations.

If a construct is not registered, a syntax error is raised.
"""

from __future__ import annotations

import ast
import typing
from functools import singledispatch

from omp4py.core.parser import Construct, Directive, Span, extract_directive, parse_directive, syntax_error
from omp4py.core.preprocessor.transformers.context import Context
from omp4py.core.preprocessor.transformers.symtable import runtime_ast
from omp4py.core.preprocessor.transformers.utils import ControlFlow, check_omp_if, unpack_if

if typing.TYPE_CHECKING:
    from collections.abc import Callable

    from omp4py.core.options import Options

__all__ = [
    "DEVICES",
    "PARSERS",
    "Context",
    "OmpTransformer",
    "StructuredBlock",
    "check_control_flow",
    "construct",
    "syntax_error_ctx",
    "team_lock",
    "with_block",
]

type StructuredBlock = ast.With | ast.If | ast.Try

DEVICES: dict[str, Callable[[Construct, StructuredBlock | None, Context], list[ast.stmt]]] = {}

PARSERS: dict[str, Callable[[str, Span, str], Directive]] = {}


def syntax_error_ctx(message: str, span: Span, ctx: Context) -> SyntaxError:
    """Create a syntax error associated with the current transformation context.

    This helper adds source and filename information to parser errors from the active
    context, ensuring consistent error reporting.

    Args:
        message (str): Error message.
        span (Span): Source span where the error occurred.
        ctx (Context): Active transformation context.

    Returns:
        SyntaxError: Constructed syntax error.
    """
    return syntax_error(message, span, ctx.full_source, ctx.opt.filename)


def check_control_flow(smt: ast.stmt, ctx: Context) -> None:
    """Validate control flow within an OpenMP structured block statement.

    Traverses the statement to detect illegal control-flow jumps
    (such as `break`, `continue`, `return`, or `yield`) that cross OpenMP
    structured block boundaries. Raises a syntax error if any invalid
    branch is found.

    Args:
        smt (ast.stmt): The statement node to check.
        ctx (Context): The active transformation context.

    Raises:
        SyntaxError: If an invalid branch to or from an OpenMP structured block is detected.
    """
    cf = ControlFlow()
    cf.visit(smt)
    if cf.found:
        msg = "invalid branch to/from OpenMP structured block"
        raise syntax_error_ctx(msg, Span.from_ast(cf.found), ctx)


@singledispatch
def construct(ctr: Construct, block: StructuredBlock | None, ctx: Context) -> list[ast.stmt]:
    """Dispatch transformation for a parsed construct.

    This function acts as the central dispatch mechanism for all OpenMP-like
    constructs. Each construct type must register an implementation that
    transforms the associated structured block, if any, or generates new
    statements.

    When a construct has an associated structured block, that block must
    always be included in the returned statements, even if only its body
    is modified. Implementations may insert additional statements before
    or after the block in the returned list, without adding them to the
    block's body. This ensures that subsequent constructs in the same
    directive can continue transforming the block.

    If no implementation is registered for the given construct, a syntax
    error is raised.

    Args:
        ctr (Construct): Parsed construct representation.
        block (StructuredBlock | None): Structured block associated with the
            construct, if any.
        ctx (Context): Active transformation context.

    Returns:
        list[ast.stmt]: Transformed AST statements.

    Raises:
        SyntaxError: If the construct is not implemented.
    """  # ruff: ignore[docstring-extraneous-returns]
    msg: str = f"'{ctr.name}' not implemented"
    raise syntax_error_ctx(msg, ctr.span, ctx)


def transform(ctr: Construct, block: StructuredBlock | None, ctx: Context) -> list[ast.stmt]:
    """Transform a construct using the configured target device.

    This function dispatches the transformation process to the appropriate
    device transformer.

    If the configured device is ``"omp"``, the default OpenMP transformation
    pipeline is used through the generic ``construct`` dispatcher.

    Otherwise, the device name is resolved against the registered device
    handlers stored in ``DEVICES``. If the device is unknown or not
    registered, a syntax error is raised with contextual information.

    Args:
        ctr (Construct): Parsed construct representation.
        block (StructuredBlock | None): Structured block associated with the
            construct, if any.
        ctx (Context): Active transformation context.

    Returns:
        list[ast.stmt]: Transformed AST statements produced by the selected
        device backend.

    Raises:
        SyntaxError: If the configured device does not exist or is
            not registered.
    """
    device_name = ctx.opt.device
    if device_name == "omp":
        return construct(ctr, block, ctx)
    if device_name not in DEVICES:
        msg = (
            f"Unknown transformation device '{device_name}'. "
            f"The configured device transformer is not registered or does not exist. "
            f"Available devices: {sorted(DEVICES)}."
        )
        raise syntax_error_ctx(msg, ctr.span, ctx)
    return DEVICES[device_name](ctr, block, ctx)


def find_decorator(ctx: Context, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> None:
    """Check the decorators of a definition and remove the OpenMP one.

    Only the first definition, the one of the object that `omp` processes, is decorated by `omp`: the closest decorator
    to the `def` has to be the OpenMP one, which is removed with all the ones that are written above it (Python applies
    those to what `omp` returns, so they must not be in the processed definition as well: they would be applied twice).
    A definition that is nested in it is not checked, and the OpenMP decorator in it is an error: the decorated one
    already processes everything that it contains.

    Args:
        ctx (Context): Active transformation context.
        node (ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            Definition node to inspect.

    Raises:
        SyntaxError: If the OpenMP decorator is not the closest one (or its alias is not the name that is used), if it
            is in a nested definition, or in a module that is processed as a whole (`omp(pkg=...)` or `omp(py=...)`),
            where its directives are already processed.
    """
    first = not ctx.decorators_checked
    ctx.decorators_checked = True
    alias = ctx.opt.alias
    last = len(node.decorator_list) - 1

    child: ast.expr
    for i, child in enumerate(node.decorator_list):
        match child:
            case (
                ast.Name(id=ctx.opt.alias)
                | ast.Attribute(attr=ctx.opt.alias)
                | ast.Call(ast.Name(id=ctx.opt.alias))
                | ast.Call(ast.Attribute(attr=ctx.opt.alias))
            ):
                if ctx.opt.is_module:
                    msg = (
                        f"Functions and classes cannot be decorated with '{alias}' when the whole module is "
                        "processed (omp(pkg=...) or omp(py=...)): remove the decorator, the directives are processed"
                    )
                    raise syntax_error_ctx(msg, Span.from_ast(child), ctx)
                if not first:
                    msg = (
                        f"A function or class inside a decorated one cannot be decorated with '{alias}': "
                        "the outer one already processes it"
                    )
                    raise syntax_error_ctx(msg, Span.from_ast(child), ctx)
                if i != last:
                    msg = f"Invalid decorator order: expected the '{alias}' decorator to be the innermost."
                    raise syntax_error_ctx(msg, Span.from_ast(child), ctx)
                node.decorator_list.clear()
                return

    if first and node.decorator_list and not ctx.opt.is_module:
        msg = (
            f"The closest decorator to the definition is not '{alias}': the decorator of omp4py has to be the "
            'innermost, and the name that is used has to be its alias (create it with omp(alias="name"))'
        )
        raise syntax_error_ctx(msg, Span.from_ast(node.decorator_list[-1]), ctx)


class OmpParser(ast.NodeVisitor):
    """AST visitor for directive detection and parsing.

    This visitor performs the first phase of the transformation pipeline,
    identifying directive expressions and parsing them into structured
    representations.

    Detected directives are stored in the transformation context and
    associated with their corresponding AST nodes for later processing
    during the transformation phase.

    Attributes:
        ctx (Context): Active transformation context.
    """

    ctx: Context

    def __init__(self, ctx: Context) -> None:
        """Initialize the parser visitor.

        Args:
            ctx (Context): Active transformation context.
        """
        self.ctx = ctx

    def visit(self, node: ast.AST) -> ast.AST:
        """Visit an AST node while maintaining the node stack.

        This method tracks the traversal path by pushing and popping nodes
        from the context stack, enabling parent-aware analysis.

        Args:
            node (ast.AST): Node to visit.

        Returns:
            ast.AST: Visited node.
        """
        self.ctx.node_stack.append(node)
        new_node: ast.AST = super().visit(node)
        self.ctx.node_stack.pop()
        return new_node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        """Process a function definition.

        Validates and removes the OpenMP decorator if present, then
        continues traversal.

        Args:
            node (ast.FunctionDef): Function definition node.
        """
        find_decorator(self.ctx, node)
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        """Process an asynchronous function definition.

        Validates and removes the OpenMP decorator if present, then
        continues traversal.

        Args:
            node (ast.AsyncFunctionDef): Async function definition node.
        """
        find_decorator(self.ctx, node)
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        """Process a class definition.

        Validates and removes the OpenMP decorator if present, then
        continues traversal.

        Args:
            node (ast.ClassDef): Class definition node.
        """
        find_decorator(self.ctx, node)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:  # noqa: C901 PLR0912
        """Process a potential directive call.

        This method detects calls to the OpenMP alias (e.g., `omp("...")`),
        validates their structure, and parses the directive string into
        a structured representation.

        The parsed directive is then associated with its corresponding
        AST node (either a statement or a `with` block) and stored in
        the context.

        Args:
            node (ast.Call): Call node to inspect.

        Raises:
            SyntaxError: If the directive usage is invalid.
        """
        name: str = self.ctx.opt.alias
        match node.func:
            case ast.Name(value) | ast.Attribute(_, value) if value == name or value in self.ctx.opt.parsers:
                name = value
            case _:
                return

        if len(node.keywords) > 0:
            msg = f"{name} () takes no keyword arguments"
            raise syntax_error_ctx(msg, Span.from_ast(node), self.ctx)

        if len(node.args) != 1:
            msg = f"{name} () takes exactly one argument ({len(node.args)} given)"
            raise syntax_error_ctx(msg, Span.from_ast(node), self.ctx)

        expr: ast.expr = node.args[0]
        if not isinstance(expr, ast.Constant) or not isinstance(expr.value, str):
            msg = f"{name} () argument needs constant string expression"
            raise syntax_error_ctx(msg, Span.from_ast(node), self.ctx)

        parent: ast.AST = self.ctx.node_stack[-2]
        grand: ast.AST = self.ctx.node_stack[-3]
        directive_node: ast.Expr | ast.With
        match parent:
            case ast.Expr():
                directive_node = parent
            case ast.withitem() if isinstance(grand, ast.With):
                if len(grand.items) > 1:
                    msg = "cannot use more than one directive item in a 'with' statement"
                    raise syntax_error_ctx(msg, Span.from_ast(node), self.ctx)

                if parent.optional_vars is not None:
                    msg = "'as' is not allowed in a directive item"
                    raise syntax_error_ctx(msg, Span.from_ast(parent.optional_vars), self.ctx)

                directive_node = grand
            case _:
                msg = f"{name} () can only be used as a statement or in a 'with' block"
                raise syntax_error_ctx(msg, Span.from_ast(node), self.ctx)

        omp_code = extract_directive(expr, self.ctx.full_source, self.ctx.opt.filename)

        if name == self.ctx.opt.alias:
            directive = parse_directive(omp_code, Span.from_ast(expr), self.ctx.full_source, self.ctx.opt.filename)
        else:
            if name not in PARSERS:
                msg = f"Unknown directive parser '{name}'. Available parsers: {sorted(self.ctx.opt.parsers)}."
                raise syntax_error_ctx(msg, Span.from_ast(node), self.ctx)
            directive = PARSERS[name](omp_code, Span.from_ast(expr), self.ctx.opt.filename)

        self.ctx.directives[directive_node] = directive


class OmpTransformer(ast.NodeTransformer):
    """AST transformer for applying OpenMP-like constructs.

    This class performs the second phase of the transformation pipeline,
    applying previously parsed directives to the AST.

    For each node associated with a directive, the corresponding construct
    handler is invoked via the `construct` dispatch function, producing
    transformed code.

    The transformer also manages scope transitions and symbol table updates
    to ensure correct variable handling during transformation.

    Attributes:
        ctx (Context): Active transformation context.
    """

    ctx: Context

    def __init__(self, full_source: str, module: ast.Module, opt: Options) -> None:
        """Initialize the transformer.

        Args:
            full_source (str): Original source code.
            module (ast.Module): Root AST node.
            opt (Options): Transformation options.
        """
        self.ctx = Context(full_source, module, opt)

    def transform(self) -> ast.Module:
        """Execute the full transformation pipeline.

        This method performs:
        1. Directive parsing using `OmpParser`
        2. AST transformation using registered constructs
        3. Execution of deferred finalizers

        Returns:
            ast.Module: Transformed AST module.
        """
        if len(self.ctx.node_stack) > 0:
            self.ctx.node_stack.pop()
            OmpParser(self.ctx).visit(self.ctx.module)
            self.ctx.active_constructs.update({node: list(d.constructs) for node, d in self.ctx.directives.items()})
            self.ctx.used_constructs.update({node: [] for node in self.ctx.directives})
            self.visit(self.ctx.module)
            [f() for f in self.ctx.finalizers]
        return self.ctx.module

    def visit(self, node: ast.AST) -> ast.AST:
        """Visit a node while updating symbol table and context state.

        This method updates the symbol table before visiting the node
        and maintains the traversal stack.

        Args:
            node (ast.AST): Node to visit.

        Returns:
            ast.AST: Transformed node.
        """
        self.ctx.symtable.update(node)
        self.ctx.node_stack.append(node)
        if isinstance(
            node,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
                ast.ListComp,
                ast.SetComp,
                ast.DictComp,
                ast.GeneratorExp,
            ),
        ):
            new_node = self.visit_new_scope(node)
        else:
            new_node: ast.AST = super().visit(node)
        self.ctx.node_stack.pop()
        return new_node

    def visit_new_scope(self, node: ast.AST) -> ast.AST:
        """Visit a node within a new scope.

        This method creates a new scope for the node, performs traversal,
        and restores the previous scope afterward.

        Args:
            node (ast.AST): Node defining a new scope.

        Returns:
            ast.AST: Transformed node.
        """
        old_scope, self.ctx.scope = self.ctx.scope, self.ctx.scope.new_child(node)
        new_node: ast.AST = super().visit(node)
        self.ctx.scope = old_scope
        return new_node

    def visit_If(self, node: ast.If) -> ast.If | list[ast.stmt]:
        """Process an `if` statement with potential OpenMP directive functions.

        If the node matches the unpack function, its body is returned directly.
        If the node matches the scope function, it creates a scope with argument
        variables marked as private.
        Otherwise, it treats the node as a standard `if` statement.

        Args:
            node (ast.If): The `if` statement node to process.

        Returns:
            ast.If | list[ast.stmt]: The transformed node or its body statements.
        """
        if (args := check_omp_if(node)) is not None:
            if args[0] == "unpack":
                self.generic_visit(node)
            elif args[0] == "scope":
                privates = args[1].split()
                old_scope, self.ctx.scope = self.ctx.scope, self.ctx.scope.new_child(node, privates)
                self.generic_visit(node)
                self.ctx.scope = old_scope
            return node.body
        self.generic_visit(node)
        return node

    def visit_With(self, node: ast.With) -> ast.With | list[ast.stmt]:
        """Process a with statement containing a directive.

        If the node is associated with a parsed directive, the corresponding
        construct is applied to its body and replaces the original node.

        Args:
            node (ast.With): With statement node.

        Returns:
            ast.With | list[ast.stmt]: Transformed node or replacement body.
        """
        if (constructs := self.ctx.active_constructs.get(node, None)) is not None:
            if not constructs:
                self.ctx.active_constructs.pop(node)
                self.generic_visit(node)
                return node.body
            match node.body:
                case [ast.With() as child] if child in self.ctx.active_constructs:
                    self.ctx.active_constructs[child][0:0] = self.ctx.active_constructs.pop(node)
                    return self.visit_With(child)
            c = constructs.pop(0)
            tmp = ast.Try(transform(c, node, self.ctx))
            self.ctx.used_constructs[node].append(c)
            node_finalizers, self.ctx.node_finalizers = self.ctx.node_finalizers, []
            self.generic_visit(tmp)
            [f() for f in node_finalizers]
            return tmp.body
        self.generic_visit(node)
        return node

    def visit_Expr(self, node: ast.Expr) -> ast.Expr | list[ast.stmt]:
        """Process a directive used as a standalone statement.

        The directive is transformed into a try block to ensure proper
        execution semantics of the resulting statements.

        Args:
            node (ast.Expr): Expression node.

        Returns:
            ast.Expr | list[ast.stmt]: Transformed node or replacement body.
        """
        if constructs := self.ctx.active_constructs.get(node, []):
            tmp = ast.Try()
            used = self.ctx.used_constructs[node]
            while constructs:
                tmp.body.extend(transform(c := constructs.pop(0), None, self.ctx))
                used.append(c)
            self.ctx.active_constructs.pop(node)
            node_finalizers, self.ctx.node_finalizers = self.ctx.node_finalizers, []
            self.generic_visit(tmp)
            [f() for f in node_finalizers]
            return tmp.body or [ast.Pass()]  # a directive that generates no code can be the only statement of a block
        self.generic_visit(node)
        return node


def with_block(ctr: Construct, block: StructuredBlock | None, ctx: Context, check_flow: bool = True) -> StructuredBlock:
    """Ensure that the directive is defined using a 'with' block.

    Args:
        ctr (Construct): The block construct.
        block (StructuredBlock | None): The structured block associated with the
            construct, if present.
        ctx (Context): The active transformation context.
        check_flow (bool): Validate control flow within the block.

    Returns:
        StructuredBlock: The validated structured block.
    """
    if block is None:
        msg = "A structured block is required; the directive must be defined using a 'with' block."
        raise syntax_error_ctx(msg, ctr.span, ctx)
    if check_flow:
        check_control_flow(block, ctx)
    return block


def team_lock(span: Span, body: list[ast.stmt]) -> ast.stmt:
    """Generate AST statements for acquiring and releasing a thread team lock.

    Args:
        span (Span): The source span associated with the lock construct.
        body (list[ast.stmt]): The list of statements to execute within the lock.

    Returns:
        ast.stmt: The statement wrapping the lock, body, and unlock.
    """
    lock: ast.stmt = span.to_ast(ast.Expr(ast.Call(runtime_ast("team_lock"))))
    unlock: ast.stmt = span.to_ast(ast.Expr(ast.Call(runtime_ast("team_unlock"))))
    return unpack_if([lock, *body, unlock])
