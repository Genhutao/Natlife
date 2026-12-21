"""Static program observations. This module never interprets submitted Python."""

import ast
import builtins
import math
import symtable
import warnings
from collections import Counter
from dataclasses import dataclass
from zlib import crc32

from .program_model import lex

BUILTINS = frozenset(dir(builtins))
BUCKETS = 4096
CHAR_BUCKETS = 8192
RADIUS = 6
EDIT_CLASSES = ("reference", "condition", "operator", "control", "literal")
OPERATORS = {"+", "-", "*", "//", "%", "+=", "-=", "&", "|", "^", "**", "<<", ">>"}
CONDITIONS = {"==", "!=", ">=", "<=", "<", ">", "in", "is", "and", "or", "not"}
CONTROL = {"for", "while", "if", "elif", "else", "break", "continue", "return"}
ROLE = {"reference": 1, "condition": 2, "operator": 3, "control": 4, "literal": 5}
GRAMMAR = (ast.If, ast.For, ast.While, ast.FunctionDef, ast.IfExp, ast.BoolOp, ast.comprehension)


def bucket(s, size):
    return crc32(s.encode("utf8")) % size


def question_grams(text):
    text = "".join(text.split())
    return [bucket(text[i:i + n], CHAR_BUCKETS) for n in (1, 2, 3) for i in range(len(text) - n + 1)] or [0]


@dataclass
class Shape:
    args: tuple
    unresolved: tuple
    errors: tuple
    graph: Counter
    slots: tuple
    bindings: tuple

    @property
    def valid(self):
        return not self.errors and not self.unresolved


def static_names(source, root):
    """Resolve function, closure, import, comprehension and local bindings without execution."""
    table = symtable.symtable(source, "<proposal>", "exec")
    top = {symbol.get_name() for symbol in table.get_symbols()
           if symbol.is_assigned() or symbol.is_imported() or symbol.is_namespace()}
    missing = set()
    todo = [table]
    while todo:
        scope = todo.pop()
        todo.extend(scope.get_children())
        for sym in scope.get_symbols():
            if (sym.is_referenced() and sym.is_global()
                    and sym.get_name() not in BUILTINS and sym.get_name() not in top):
                missing.add(sym.get_name())
    errors = []

    def check(node, loops, function):
        if isinstance(node, (ast.Break, ast.Continue)) and not loops:
            errors.append("loop_exit")
        if isinstance(node, (ast.Return, ast.Yield, ast.YieldFrom)) and not function:
            errors.append("outer_return")
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            args = node.args
            names = [a.arg for a in args.posonlyargs + args.args + args.kwonlyargs]
            names.extend(a.arg for a in (args.vararg, args.kwarg) if a is not None)
            if len(names) != len(set(names)):
                errors.append("duplicate")
            loops = 0
            function = True
        if isinstance(node, ast.ClassDef):
            function = False
            loops = 0
        for key, value in ast.iter_fields(node):
            depth = loops + int(isinstance(node, (ast.For, ast.AsyncFor, ast.While)) and key == "body")
            if isinstance(value, ast.AST):
                check(value, depth, function)
            elif isinstance(value, list):
                for child in value:
                    if isinstance(child, ast.AST):
                        check(child, depth, function)

    check(root, 0, False)
    return tuple(sorted(missing)), errors


def code_shape(source):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        try:
            root = ast.parse(source)
            missing, errors = static_names(source, root)
        except (SyntaxError, ValueError, RecursionError, OverflowError):
            return Shape((), (), ("syntax",), Counter(), (), ())
    entry = [x for x in root.body if isinstance(x, ast.FunctionDef) and x.name == "solve"]
    if len(entry) != 1:
        return Shape((), missing, ("entry",), Counter(), (), ())
    fn = entry[0]
    args = tuple(a.arg for a in fn.args.posonlyargs + fn.args.args)
    uses = {}
    stores = set(args)
    graph = Counter()
    exits = set()

    def add(value):
        graph[bucket(value, BUCKETS)] += 1

    def walk(node, parent, field, branch, bindings, depth=0):
        kind = node.__class__.__name__
        add(kind)
        add(f"{parent}.{field}/{kind}")
        if isinstance(node, (ast.Return, ast.Yield, ast.YieldFrom)) and depth == 1:
            exits.add(kind)
        if isinstance(node, (ast.FunctionDef, ast.Lambda)):
            depth += 1
            bindings = dict(bindings)
            for i, arg in enumerate(node.args.posonlyargs + node.args.args):
                bindings[arg.arg] = "arg" + str(i)
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load):
                uses[(node.lineno, node.col_offset)] = node.id
                add(f"{bindings.get(node.id, node.id)}>{parent}.{field}")
                add(f"{branch}/{parent}/{node.id}")
            elif isinstance(node.ctx, ast.Store):
                stores.add(node.id)
                bindings.setdefault(node.id, branch + "." + parent)
        if isinstance(node, ast.Attribute):
            add(f"{branch}/{node.attr}")
        if isinstance(node, (ast.cmpop, ast.boolop, ast.operator, ast.unaryop, ast.Return)):
            add(f"{branch}:{kind}")
        if isinstance(node, ast.Constant):
            add(f"{parent}={repr(node.value)[:24]}")
        if isinstance(node, GRAMMAR):
            branch = kind
        for key, value in ast.iter_fields(node):
            if isinstance(value, ast.AST):
                walk(value, kind, key, branch, bindings, depth)
            elif isinstance(value, list):
                for child in value:
                    if isinstance(child, ast.AST):
                        walk(child, kind, key, branch, bindings, depth)

    try:
        walk(fn, "Module", "body", "entry", {})
    except RecursionError:
        return Shape((), missing, ("depth",), Counter(), (), ())
    if not exits:
        errors.append("no_exit")
    slots = []
    line, column = 1, 0
    # Python AST column offsets count UTF-8 bytes. Lexical tokens may include leading spaces.
    for i, token in enumerate(lex(source)):
        word = token.strip()
        pos = (line, column + len(token) - len(token.lstrip(" ")))
        if pos in uses and uses[pos] == word and word not in BUILTINS:
            slots.append((i, "reference"))
        elif word in CONTROL:
            slots.append((i, "control"))
        elif word in CONDITIONS:
            slots.append((i, "condition"))
        elif word in OPERATORS:
            slots.append((i, "operator"))
        elif word.isdecimal():
            slots.append((i, "literal"))
        if "\n" in token:
            line += token.count("\n")
            column = len(token.rsplit("\n", 1)[1].encode("utf8"))
        else:
            column += len(token.encode("utf8"))
    return Shape(args, missing, tuple(errors), graph, tuple(slots), tuple(sorted(stores)))


def graph_weights(graph):
    return [math.log1p(v) for v in graph.values()]


def neighborhoods(ids, slots):
    # Exclude the target. The model must predict it from the two surrounding spans.
    seq = [0] * RADIUS + list(ids) + [0] * RADIUS
    return [seq[i:i + RADIUS] + seq[i + RADIUS + 1:i + 2 * RADIUS + 1] + [ROLE[group]]
            for i, group in slots]
