from __future__ import annotations

import ast

from omp4py.core.parser.tree import Task, Taskwait, Taskyield  # noqa: TC001 required
from omp4py.core.preprocessor.transformers.scopes import create_scope
from omp4py.core.preprocessor.transformers.symtable import omp_name, runtime_ast
from omp4py.core.preprocessor.transformers.transformer import (
    Context,
    StructuredBlock,
    construct,
    syntax_error_ctx,
    with_block,
)
from omp4py.core.preprocessor.transformers.utils import fix_body_locations

__all__ = []


@construct.register
def _(ctr: Task, block: StructuredBlock | None, ctx: Context) -> list[ast.stmt]:
    block = with_block(ctr, block, ctx)
    f_name: str = omp_name(ctx, "task")
    f_ast: ast.FunctionDef = ctr.span.to_ast(ast.FunctionDef(f_name, ast.arguments(), body=[block]))

    creation: list[ast.stmt] = []
    create_scope(
        ctr,
        ctx,
        f_ast.body,
        ctr.default,
        ctr.shared,
        ctr.private,
        ctr.first_private,
        new_python_scope=f_ast,
        creation_inits=creation,
    )

    undeferred_ast: ast.expr = ast.Constant(False)
    final_ast: ast.expr = ast.Constant(False)
    priority_ast: ast.expr = ast.Constant(0)

    if ctr.if_:
        undeferred_ast = ctr.if_.span.to_ast(ast.UnaryOp(ast.Not(), ctr.if_.expr.value))

    if ctr.priority:
        priority_ast = ctr.priority.expr.value

    if ctr.final:
        final_ast = ctr.final.span.to_ast(ast.Call(ast.Name("bool"), [ctr.final.finalize.value]))

    untied_ast: ast.expr = ast.Constant(False)

    if ctr.untied:
        untied_ast = ast.Constant(True)
        if ctr.untied.can_change_threads:
            untied_ast = ctr.untied.can_change_threads.value

    task_ast: ast.expr = ast.Name(f_name)
    definition: ast.stmt = f_ast

    if creation:
        factory_name: str = omp_name(ctx, "task_factory")
        definition = ctr.span.to_ast(
            ast.FunctionDef(factory_name, ast.arguments(), body=[*creation, f_ast, ast.Return(ast.Name(f_name))]),
        )
        task_ast = ast.Call(ast.Name(factory_name), [])

    parallel_run: ast.Expr = ctr.span.to_ast(
        ast.Expr(
            ast.Call(
                runtime_ast("spawn"),
                [task_ast, undeferred_ast, final_ast, priority_ast, untied_ast],
            ),
        ),
    )

    if ctr.depend:
        msg = "task depends is not implemented yet"
        raise syntax_error_ctx(msg, ctr.depend[0].span, ctx)

    return fix_body_locations([definition, parallel_run])


@construct.register
def _(ctr: Taskwait, block: StructuredBlock | None, ctx: Context) -> list[ast.stmt]:
    taskwait: ast.stmt = ctr.span.to_ast(ast.Expr(ast.Call(runtime_ast("taskwait"))))
    ast.fix_missing_locations(taskwait)

    return [taskwait] + ([block] if block is not None else [])


@construct.register
def _(ctr: Taskyield, block: StructuredBlock | None, ctx: Context) -> list[ast.stmt]:
    taskyield: ast.stmt = ctr.span.to_ast(ast.Expr(ast.Call(runtime_ast("taskyield"))))
    ast.fix_missing_locations(taskyield)

    return [taskyield] + ([block] if block is not None else [])
