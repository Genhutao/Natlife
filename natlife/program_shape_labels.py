"""Training-only abstract labels. No code interpretation, program execution or evaluation input.

Each target describes reusable properties of one function. Assignment and control
dependence are conservative may-dependencies, not claims of semantic equivalence.
The caller supplies alpha-normalised functions so local names cannot leak into
the shape vectors. Unknown facts have label -1 and contribute no direct loss.
"""

from __future__ import annotations

import ast
from collections import Counter, defaultdict

ARGUMENTS = 6
TYPES = ("number", "text", "sequence", "nested", "row2", "row3", "row4", "row5")
USES = (
    "read",
    "reused",
    "iter",
    "length",
    "bound",
    "indexed",
    "index",
    "slice",
    "write",
    "compared",
    "arithmetic",
    "guard",
    "passed",
    "unpack",
    "mutated",
    "returned",
    "feeds_return",
    "feeds_guard",
    "feeds_update",
    "feeds_loop",
    "feeds_index",
    *(f"joint{i}" for i in range(ARGUMENTS)),
)
FLOW = (
    "For",
    "While",
    "If",
    "IfExp",
    "Break",
    "Continue",
    "AugAssign",
    "Subscript",
    "Slice",
    "Tuple",
    "List",
    "Dict",
    "Set",
    "ListComp",
    "GeneratorExp",
    "comprehension",
    "nested_loop",
    "nested_function",
    "many_returns",
    "update",
    "read_modify_write",
    "indexed_write",
    "unpack",
    "early_return",
    "many_loops",
)
OPS = (
    "Add",
    "Sub",
    "Mult",
    "FloorDiv",
    "Div",
    "Mod",
    "Pow",
    "BitAnd",
    "BitOr",
    "BitXor",
    "LShift",
    "RShift",
    "And",
    "Or",
    "Not",
    "Eq",
    "NotEq",
    "Lt",
    "LtE",
    "Gt",
    "GtE",
    "In",
    "NotIn",
    "Is",
    "IsNot",
    "USub",
)
MUTATE = frozenset(
    (
        "append",
        "extend",
        "remove",
        "add",
        "discard",
        "pop",
        "popleft",
        "appendleft",
        "sort",
        "reverse",
        "update",
        "insert",
        "clear",
    )
)
CALLS = (
    "len",
    "range",
    "enumerate",
    "zip",
    "reversed",
    "sorted",
    "sum",
    "min",
    "max",
    "abs",
    "any",
    "all",
    "get",
    "items",
    "values",
    "keys",
    "list",
    "dict",
    "set",
    "tuple",
    "deque",
    "Counter",
    "defaultdict",
    "bisect_left",
    "bisect_right",
    "heappush",
    "heappop",
    *sorted(MUTATE),
)
GROUPS = (
    tuple(f"arity.{i}" for i in range(ARGUMENTS + 2))
    + tuple(f"result.{k}" for k in TYPES),
    *(
        tuple(f"arg{i}.{k}" for k in ("present", *TYPES, *USES))
        for i in range(ARGUMENTS)
    ),
    tuple("flow." + k for k in FLOW),
    tuple("op." + k for k in OPS),
    tuple("call." + k for k in CALLS),
)
FIELDS = tuple(k for g in GROUPS for k in g)
WIDTHS = tuple(map(len, GROUPS))


def type_bits(shape):
    """Do not count missing observations or unknown element ranks as negatives."""
    kind = shape[0]
    if kind not in {"num", "text", "list", "tuple"}:
        return [-1] * len(TYPES)
    container = kind in ("list", "tuple")
    first = [int(kind == "num"), int(kind == "text"), int(container)]
    if not container:
        return first + [0] * 5
    inner = shape[1]
    if inner[0] == "unknown":
        return first + [-1] * 5
    fixed = len(inner) - 1 if inner[0] == "tuple" else 0
    return (
        first
        + [int(inner[0] in ("tuple", "list"))]
        + [int(fixed == n) for n in range(2, 6)]
    )


def names(node):
    return {
        n.id
        for n in ast.walk(node)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }


def root_names(node):
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, (ast.Attribute, ast.Subscript)):
        return root_names(node.value)
    if isinstance(node, (ast.Tuple, ast.List)):
        return set().union(*(root_names(v) for v in node.elts))
    return set()


def abstract(source, signature):
    """Compute a fixed-width multilabel description of an accepted course AST."""
    fn = ast.parse(source).body[0]
    args = [a.arg for a in fn.args.args]
    arg_types, result_type = signature
    if len(args) != len(arg_types):
        raise ValueError("I/O and formal parameter count disagree")
    seen, calls = set(), set()
    read, roles, links = Counter(), defaultdict(set), defaultdict(set)
    returns, together = [], []

    def assign(target, sources, control, *, update=False):
        dst = root_names(target)
        if isinstance(target, (ast.Tuple, ast.List)):
            seen.add("unpack")
            roles["unpack"].update(sources)
        if isinstance(target, (ast.Subscript, ast.Attribute)):
            seen.add("indexed_write")
            sources = sources | names(target)
            update = True
        if update or dst & sources:
            seen.update(("read_modify_write", "update"))
            roles["update"].update(sources | dst | control)
        roles["write"].update(dst)
        for k in dst:
            links[k].update((sources | control) - {k})
        together.append(sources)

    def visit(node, control, depth=0, nested=False):
        seen.add(type(node).__name__)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            read[node.id] += 1
        if isinstance(node, ast.FunctionDef):
            seen.add("nested_function")
            # Include closed-over inputs in uses of the local function.
            links[node.name].update(names(node))
            nested = True
        if isinstance(node, (ast.For, ast.While, ast.comprehension)):
            if depth:
                seen.add("nested_loop")
            depth += 1
            loop = names(node.test if isinstance(node, ast.While) else node.iter)
            roles["loop"].update(loop)
            if not isinstance(node, ast.While):
                roles["iter"].update(root_names(node.iter))
                assign(node.target, loop, control)
            control = control | loop
        if isinstance(node, (ast.If, ast.IfExp, ast.While)):
            test = names(node.test)
            roles["guard"].update(test)
            control = control | test
        if isinstance(node, ast.Return) and not nested:
            used = names(node)
            roles["returned"].update(used)
            returns.append(used | control)
            if depth or control:
                seen.add("early_return")
        if isinstance(node, ast.Assign):
            for t in node.targets:
                assign(t, names(node.value), control)
        if isinstance(node, ast.AugAssign):
            assign(node.target, names(node.value), control, update=True)
        if isinstance(node, ast.Subscript):
            roles["indexed"].update(root_names(node.value))
            roles["index"].update(names(node.slice))
            if isinstance(node.slice, ast.Slice):
                roles["slice"].update(root_names(node.value))
            together.append(names(node))
        if isinstance(node, (ast.Compare, ast.BinOp)):
            operands = names(node)
            roles["compared" if isinstance(node, ast.Compare) else "arithmetic"].update(
                operands
            )
            together.append(operands)
        if isinstance(node, ast.Call):
            call = getattr(node.func, "id", getattr(node.func, "attr", None))
            calls.add(call)
            operands = set().union(*(names(a) for a in node.args))
            roles["passed"].update(operands)
            if call in (
                "len",
                "range",
                "enumerate",
                "zip",
                "sorted",
                "reversed",
                "sum",
            ):
                role = {"len": "length", "range": "bound"}.get(call, "iter")
                roles[role].update(operands)
            if call in MUTATE and isinstance(node.func, ast.Attribute):
                dst = node.func.value
                roles["mutated"].update(root_names(dst))
                assign(dst, operands, control, update=True)
            if call in ("heappush", "heappop") and node.args:
                roles["mutated"].update(root_names(node.args[0]))
                assign(node.args[0], operands, control, update=True)
        for child in ast.iter_child_nodes(node):
            visit(child, control, depth, nested)

    for node in fn.body:
        visit(node, set())
    if len(returns) > 1:
        seen.add("many_returns")
    if (
        sum(
            isinstance(n, (ast.For, ast.While, ast.comprehension)) for n in ast.walk(fn)
        )
        > 1
    ):
        seen.add("many_loops")

    def ancestors(xs):
        pool = set(xs)
        todo = list(xs)
        while todo:
            more = links[todo.pop()] - pool
            todo.extend(more)
            pool.update(more)
        return pool.intersection(args)

    roles["read"].update(read)
    roles["reused"].update(k for k, v in read.items() if v > 1)
    roles["feeds_return"] = ancestors(set().union(*returns))
    for role in ("loop", "guard", "index", "update"):
        roles["feeds_" + role] = ancestors(roles[role])
    for joint in together:
        closure = ancestors(joint)
        for i, a in enumerate(args[:ARGUMENTS]):
            if a in closure:
                roles[f"joint{i}"].update(closure - {a})

    bits = [int(i == min(len(args), ARGUMENTS + 1)) for i in range(ARGUMENTS + 2)]
    bits.extend(type_bits(result_type))
    for i in range(ARGUMENTS):
        if i >= len(args):
            bits.extend([0] + [-1] * (len(TYPES) + len(USES)))
            continue
        bits.append(1)
        bits.extend(type_bits(arg_types[i]))
        bits.extend(int(args[i] in roles[k]) for k in USES)
    bits.extend(int(k in seen) for k in (*FLOW, *OPS))
    bits.extend(int(k in calls) for k in CALLS)
    if len(bits) != len(FIELDS):
        raise ValueError("shape label width mismatch")
    return bits
