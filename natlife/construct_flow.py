"""Detect a local read before any preceding binding, including augmented assignment.

This is a conservative source-order check. Conditional reachability and inferred types
are outside its scope. Only the static Python tree is traversed.
"""

import ast
import warnings


def read_before_write(source):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        try:
            tree = ast.parse(source)
        except (SyntaxError, ValueError, OverflowError, RecursionError):
            return ()
    problems = set()

    class Flow(ast.NodeVisitor):
        def __init__(self, fn):
            self.bound = {a.arg for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs}
            self.bound.update(a.arg for a in (fn.args.vararg, fn.args.kwarg) if a)
            self.early = set()
            self.external = set()

        def bind(self, name):
            if name in self.early and name not in self.external:
                problems.add(name)
            self.bound.add(name)

        def load(self, name):
            if name not in self.bound:
                self.early.add(name)

        def visit_Global(self, node):
            self.external.update(node.names)

        visit_Nonlocal = visit_Global

        def visit_FunctionDef(self, node):
            self.bind(node.name)

        visit_AsyncFunctionDef = visit_FunctionDef
        visit_ClassDef = visit_FunctionDef

        def visit_Lambda(self, node):
            pass

        def visit_Name(self, node):
            if isinstance(node.ctx, ast.Load):
                self.load(node.id)
            elif isinstance(node.ctx, ast.Store):
                self.bind(node.id)

        def visit_Assign(self, node):
            self.visit(node.value)
            for target in node.targets:
                self.visit(target)

        def visit_AugAssign(self, node):
            if isinstance(node.target, ast.Name):
                self.load(node.target.id)
            self.visit(node.value)
            self.visit(node.target)

        def visit_NamedExpr(self, node):
            self.visit(node.value)
            self.visit(node.target)

        def visit_For(self, node):
            self.visit(node.iter)
            self.visit(node.target)
            for stmt in node.body + node.orelse:
                self.visit(stmt)

        def visit_Import(self, node):
            for alias in node.names:
                self.bind(alias.asname or alias.name.split(".")[0])

        visit_ImportFrom = visit_Import

        def visit_ListComp(self, node):
            # Only the outermost iterable is evaluated in the enclosing lexical scope.
            self.visit(node.generators[0].iter)

        visit_DictComp = visit_ListComp
        visit_GeneratorExp = visit_ListComp
        visit_SetComp = visit_ListComp

    try:
        for fn in ast.walk(tree):
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                flow = Flow(fn)
                for stmt in fn.body:
                    flow.visit(stmt)
    except RecursionError:
        return ()
    return tuple(sorted(problems))
