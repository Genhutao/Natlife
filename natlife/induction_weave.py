"""Recombine generated Python using live values at statement boundaries.

The only inputs are the current models' proposals. The caller never supplies
any reference programs, examples, tests or task-specific templates. Static
analysis requires an unambiguous correspondence for every transferred value.
"""

import ast
import keyword
from collections import Counter
from dataclasses import dataclass

from .construct_flow import read_before_write
from .construct_structure import code_shape
from .induction_codec import encode_arguments, function


def profile(node):
    if isinstance(node, (ast.List, ast.ListComp)):
        return "sequence"
    if isinstance(node, (ast.Dict, ast.DictComp)):
        return "dictionary"
    if isinstance(node, (ast.Set, ast.SetComp)):
        return "set"
    if isinstance(node, ast.Constant):
        return type(node.value).__name__
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        return "call:" + node.func.id
    return type(node).__name__


def exposed(body):
    """Source-order visible local definitions and method use before a cut."""
    records = {}

    def observe(name, flag):
        records.setdefault(name, Counter())[flag] += 1

    def visit(node):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            observe(node.name, "callable")
            return
        if isinstance(node, (ast.ListComp, ast.GeneratorExp, ast.Lambda, ast.DictComp, ast.SetComp)):
            return
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    observe(target.id, "init:" + profile(node.value))
        if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            observe(node.target.id, "update:" + type(node.op).__name__)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
        ):
            observe(node.func.value.id, "method:" + node.func.attr)
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            observe(node.value.id, "index:" + type(node.ctx).__name__)
        for child in ast.iter_child_nodes(node):
            visit(child)

    for statement in body:
        visit(statement)
    return {k: v for k, v in records.items() if any(c.startswith("init:") or c == "callable" for c in v)}


def overlap(a, b):
    return sum((a & b).values()) / max(sum((a | b).values()), 1)


@dataclass
class Cut:
    prefix: str
    suffix: str
    line: int
    body: list
    arity: int
    exposed: dict
    free: tuple
    blocked: set


def cuts(src):
    """Inspect complete top-level sections only. No text or character heuristics."""
    fn = function(src)
    if fn is None or len(fn.body) < 2:
        return
    lines = src.splitlines(True)
    arity = len(fn.args.args)
    first = fn.body[0].lineno - 1
    header = "".join(lines[:first])
    for k in range(len(fn.body) - 1, max(len(fn.body) - 7, 0), -1):
        offset = fn.body[k].lineno - 1
        if offset <= first:
            continue
        if fn.body[k - 1].end_lineno > offset:
            continue
        if isinstance(fn.body[k - 1], (ast.Return, ast.Raise)):
            continue
        start = "".join(lines[:offset])
        rest = "".join(lines[offset:])
        if len(rest) > 650:
            break
        mini = header + rest
        shape = code_shape(mini)
        if shape.errors:
            continue
        free = tuple(sorted(set(shape.unresolved) | set(read_before_write(mini))))
        if not 1 <= len(free) <= 4:
            continue
        local = exposed(fn.body[:k])
        if not set(free) <= set(local):
            continue
        block = fn.body[k:]
        stores = {
            x.id
            for stmt in block
            for x in ast.walk(stmt)
            if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store)
        }
        yield Cut(start, rest, offset, block, arity, local, free, stores)


def attach(left, right):
    if left.arity != right.arity or left.prefix == right.prefix or left.suffix == right.suffix:
        return None
    renames = {}
    reserved = set()
    for name in right.free:
        if name in left.exposed and overlap(left.exposed[name], right.exposed[name]) >= 0.5:
            reserved.add(name)
            continue
        if name in right.blocked:
            return None
        scored = sorted(
            (
                (overlap(role, right.exposed[name]), key)
                for key, role in left.exposed.items()
                if key not in reserved and key not in right.blocked and key not in right.free
            ),
            reverse=True,
        )
        if (
            not scored
            or scored[0][0] < 0.65
            or (len(scored) > 1 and scored[1][0] + 0.15 >= scored[0][0])
        ):
            return None
        best = scored[0][1]
        reserved.add(best)
        renames[name] = best
    # Byte offsets are the Python AST's native column addresses.
    suffix = right.suffix.encode("utf8").splitlines(True)
    where = {}
    if renames:
        for statement in right.body:
            for node in ast.walk(statement):
                if isinstance(node, ast.Name) and node.id in renames:
                    where[node.lineno - right.line - 1, node.col_offset] = node.id
    for (line, pos), name in sorted(where.items(), reverse=True):
        raw = name.encode("utf8")
        if suffix[line][pos : pos + len(raw)] != raw:
            return None
        suffix[line] = suffix[line][:pos] + renames[name].encode("utf8") + suffix[line][pos + len(raw) :]
    return left.prefix + b"".join(suffix).decode("utf8")


def weave(proposals, max_joins=28):
    """Breadth-first joins across distinct candidates, dropping unresolved graphs."""
    if max_joins < 1:
        return
    seen = set()
    pieces = []
    for proposal in proposals:
        canonical = encode_arguments(proposal)
        if canonical and canonical not in seen:
            seen.add(canonical)
            pieces.append(list(cuts(canonical)))
    if len(pieces) < 2:
        return
    added = 0
    for level in range(max(map(len, pieces))):
        for i, lefts in enumerate(pieces):
            if level >= len(lefts):
                continue
            left = lefts[level]
            for j, rights in enumerate(pieces):
                if i == j:
                    continue
                for right in rights:
                    candidate = attach(left, right)
                    if candidate is None or candidate in seen:
                        continue
                    seen.add(candidate)
                    if not code_shape(candidate).valid or read_before_write(candidate):
                        continue
                    yield candidate
                    added += 1
                    if added >= max_joins:
                        return


def restore_names(src, arguments):
    """Optionally translate positional addresses back to available unshadowed names."""
    fn = function(src)
    if fn is None or not arguments or len(arguments) != len(fn.args.args):
        return src
    if any(not x.isidentifier() or keyword.iskeyword(x) for x in arguments):
        return src
    if len(set(arguments)) != len(arguments):
        return src
    mapping = {a.arg: n for a, n in zip(fn.args.args, arguments, strict=True)}
    if any(not k.startswith("_arg") for k in mapping):
        return src
    occupied = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Name):
            occupied.add(node.id)
        elif isinstance(node, ast.arg):
            occupied.add(node.arg)
        elif isinstance(node, ast.FunctionDef):
            occupied.add(node.name)
        elif isinstance(node, ast.alias):
            occupied.add(node.asname or node.name)
    if set(arguments) & occupied:
        return src
    rows = src.encode("utf8").splitlines(True)
    changes = []
    for node in ast.walk(fn):
        word = node.id if isinstance(node, ast.Name) else node.arg if isinstance(node, ast.arg) else None
        if word in mapping:
            changes.append((node.lineno - 1, node.col_offset, word))
    for i, pos, word in sorted(changes, reverse=True):
        old = word.encode()
        if rows[i][pos : pos + len(old)] != old:
            return src
        rows[i] = rows[i][:pos] + mapping[word].encode() + rows[i][pos + len(old) :]
    result = b"".join(rows).decode("utf8")
    if encode_arguments(result) != src:
        return src
    return result
