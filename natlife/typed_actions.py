"""Abstract values and local corrections for AST action hypotheses.

All shape reasoning is over syntax or *training* values. This module never runs
a candidate. Shapes are small immutable tuples, including heterogeneous products
and homogeneous containers with an element shape.
"""

import ast
import copy
import math
from collections import Counter

import torch

from .construct_eval import clean
from .program_actions import Grammar, Invalid, encode

ANY = ("unknown",)
INT = ("num",)
TEXT = ("text",)
NULL = ("null",)
FN = ("fn",)
SIZED = {"list", "tuple", "text", "dict", "set", "deque"}
ACCESS = {"list", "tuple", "text", "dict", "deque"}
FIELDS = (
    "arity",
    "iterable",
    "indexable",
    "index",
    "numeric",
    "combine",
    "unpack",
    "method",
    "call",
    "mutable",
    "bound",
    "result",
    "unused",
    "literal_index",
    "zero",
)


def join(a, b):
    if a == b:
        return a
    if a == ANY:
        return b
    if b == ANY:
        return a
    if a == NULL:
        return b
    if b == NULL:
        return a
    if a[0] == b[0] and len(a) == len(b):
        return (a[0], *(join(x, y) for x, y in zip(a[1:], b[1:], strict=True)))
    return ANY


def combine(items):
    result = ANY
    for value in items:
        result = join(result, value)
    return result


def element(shape):
    if shape[0] == "tuple":
        return combine(shape[1:])
    if shape[0] == "text":
        return TEXT
    if shape[0] == "dict":
        return ANY
    return shape[1] if len(shape) == 2 else ANY


def observed(values, *, nested=False):
    """Infer array rank and fixed row widths from multiple approved examples."""
    seq = [x for x in values if x is not None]
    if not seq:
        return ANY
    if all(type(x) in (int, bool, float) for x in seq):
        return INT
    if all(isinstance(x, str) for x in seq):
        return TEXT
    if all(isinstance(x, (list, tuple)) for x in seq):
        widths = {len(x) for x in seq}
        if nested and len(widths) == 1 and 2 <= len(seq[0]) <= 5:
            return (
                "tuple",
                *(observed(column, nested=True) for column in zip(*seq, strict=True)),
            )
        inner = observed([part for row in seq for part in row], nested=True)
        return ("list", inner)
    return ANY


def signature_examples(examples):
    args = zip(*(x for x, _ in examples), strict=True)
    return tuple(observed(a) for a in args), observed([y for _, y in examples])


def signature_syntax(source):
    """Weak labels for older verified rows with no retained I/O examples."""
    fn = ast.parse(source).body[0]
    names = [a.arg for a in fn.args.args]
    evidence = {k: Counter() for k in names}

    def see(node, shape):
        if isinstance(node, ast.Name) and node.id in evidence:
            evidence[node.id][shape] += 1

    for n in ast.walk(fn):
        if isinstance(n, ast.Subscript):
            see(n.value, ("list", ANY))
            see(n.slice, INT)
            if isinstance(n.value, ast.Subscript):
                see(n.value.value, ("list", ("list", ANY)))
        if isinstance(n, (ast.For, ast.comprehension)):
            see(n.iter, ("list", ANY))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            if n.func.id in ("len", "sorted", "reversed", "enumerate") and n.args:
                see(n.args[0], ("list", ANY))
            elif n.func.id == "range":
                for item in n.args:
                    see(item, INT)
        if isinstance(n, ast.Attribute) and n.attr in (
            "lower",
            "startswith",
            "replace",
            "isdigit",
        ):
            see(n.value, TEXT)
    args = tuple(
        (counts.most_common(1)[0][0] if counts else ANY) for counts in evidence.values()
    )
    return args, ANY


class ShapedGrammar(Grammar):
    """Refine the existing lexical grammar with the inferred formal argument kinds."""

    def __init__(self, policy, args):
        super().__init__(policy)
        self.args = args

    def enter(self, node, count):
        formal = super().enter(node, count)
        if len(self.frames) == 1:
            for arg, kind in zip(formal.args, self.args, strict=False):
                self.live[arg.arg] = kind[0]
        return formal


class Trace:
    def __init__(self, code, args, result=ANY):
        self.tree = ast.parse(code)
        fn = self.tree.body[0]
        names = [arg.arg for arg in fn.args.args]
        self.env = {
            name: args[i] if i < len(args) else ANY for i, name in enumerate(names)
        }
        self.outputs = []
        self.fix = []
        self.bad = Counter()
        self.bad["arity"] = abs(len(names) - len(args))
        used = {
            n.id
            for n in ast.walk(fn)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
        }
        self.bad["unused"] = len(set(names) - used)
        self.block(fn.body)
        if (
            result != ANY
            and self.outputs
            and all(value != ANY and value[0] != result[0] for value in self.outputs)
        ):
            self.bad["result"] += 1

    def need(self, node, actual, kinds, reason):
        if actual == ANY or actual[0] in kinds:
            return
        self.bad[reason] += 1
        if isinstance(node, ast.Name):
            options = [
                key
                for key, value in self.env.items()
                if value[0] in kinds and key != node.id
            ]
            if options:
                self.fix.append((node.lineno, node.col_offset, tuple(options)))

    def index(self, node, write=False):
        base = self.expr(node.value)
        key = self.expr(node.slice)
        self.need(
            node.value,
            base,
            {"list", "dict", "deque"} if write else ACCESS,
            "mutable" if write else "indexable",
        )
        if isinstance(node.slice, ast.Slice):
            return base
        if base[0] not in ("unknown", "dict"):
            self.need(node.slice, key, {"num"}, "index")
        if (
            base[0] == "tuple"
            and isinstance(node.slice, ast.Constant)
            and type(node.slice.value) is int
        ):
            idx = node.slice.value
            if 0 <= idx < len(base) - 1:
                return base[idx + 1]
            self.bad["bound"] += 1
        if isinstance(node.value, ast.Constant):
            self.bad["literal_index"] += 1
        return base[1] if base[0] == "dict" else element(base)

    def bind(self, target, value):
        if isinstance(target, ast.Name):
            self.env[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            self.need(target, value, SIZED, "unpack")
            if value[0] == "tuple" and len(value) - 1 != len(target.elts):
                self.bad["unpack"] += 1
            for i, child in enumerate(target.elts):
                part = (
                    value[i + 1]
                    if value[0] == "tuple" and i + 1 < len(value)
                    else element(value)
                )
                self.bind(child, part)
        elif isinstance(target, ast.Subscript):
            self.index(target, True)
            if isinstance(target.value, ast.Name):
                name = target.value.id
                base = self.env.get(name, ANY)
                if base[0] in ("list", "dict", "deque"):
                    self.env[name] = (base[0], join(base[1], value))

    def call(self, node):
        args = [self.expr(a) for a in node.args]
        for entry in node.keywords:
            self.expr(entry.value)
        first = args[0] if args else ANY
        if isinstance(node.func, ast.Attribute):
            recv = node.func.value
            shape = self.expr(recv)
            attr = node.func.attr
            accepted = {
                "append": {"list", "deque"},
                "appendleft": {"deque"},
                "popleft": {"deque"},
                "get": {"dict"},
                "items": {"dict"},
                "values": {"dict"},
                "setdefault": {"dict"},
                "extend": {"list", "deque"},
                "add": {"set"},
                "join": {"text"},
                "lower": {"text"},
                "isdigit": {"text"},
                "bit_count": {"num"},
                "sort": {"list"},
                "reverse": {"list", "deque"},
                "pop": {"list", "set", "deque", "dict"},
            }
            if attr in accepted:
                self.need(recv, shape, accepted[attr], "method")
            if (
                attr in ("append", "appendleft", "extend", "add")
                and isinstance(recv, ast.Name)
                and len(shape) == 2
            ):
                part = element(first) if attr == "extend" else first
                self.env[recv.id] = (shape[0], join(shape[1], part))
            if attr in ("pop", "popleft"):
                return element(shape)
            if attr in ("get", "setdefault"):
                return shape[1] if shape[0] == "dict" else ANY
            if attr in ("join", "lower", "replace"):
                return TEXT
            if attr in ("count", "index", "isdigit", "bit_length", "bit_count"):
                return INT
            if attr in ("append", "appendleft", "extend", "add", "sort", "reverse"):
                return NULL
            return ANY
        if not isinstance(node.func, ast.Name):
            return ANY
        name = node.func.id
        if name in self.env:
            self.need(node.func, self.env[name], {"fn"}, "call")
        if name == "range":
            for arg, shape in zip(node.args, args, strict=True):
                self.need(arg, shape, {"num"}, "numeric")
            return ("list", INT)
        if args and (
            name
            in ("len", "sorted", "reversed", "enumerate", "list", "set", "deque", "sum")
            or (len(args) == 1 and name in ("max", "min"))
        ):
            self.need(node.args[0], first, SIZED, "iterable")
        if name in (
            "abs",
            "float",
            "int",
            "ord",
            "sum",
            "len",
            "bisect_left",
            "bisect_right",
            "all",
            "any",
        ):
            if name == "abs" and args:
                self.need(node.args[0], first, {"num"}, "numeric")
            return INT
        if name in ("min", "max"):
            return element(first) if len(args) == 1 else combine(args)
        if name == "str":
            return TEXT
        if name in ("sorted", "list", "reversed", "set", "deque"):
            return (name if name in ("set", "deque") else "list", element(first))
        if name in ("Counter", "defaultdict", "dict"):
            return ("dict", INT if name == "Counter" else ANY)
        if name == "enumerate":
            return ("list", ("tuple", INT, element(first)))
        if name == "zip":
            return ("list", ("tuple", *(element(a) for a in args)))
        if name == "heappop":
            return element(first)
        if name == "heappush" and len(args) == 2 and isinstance(node.args[0], ast.Name):
            self.env[node.args[0].id] = ("list", join(element(first), args[1]))
        return ANY

    def expr(self, node):
        if node is None:
            return NULL
        if isinstance(node, ast.Constant):
            if node.value is None:
                return NULL
            return TEXT if isinstance(node.value, str) else INT
        if isinstance(node, ast.Name):
            return self.env.get(node.id, ANY)
        if isinstance(node, ast.Tuple):
            return ("tuple", *(self.expr(x) for x in node.elts))
        if isinstance(node, (ast.List, ast.Set)):
            return (
                "list" if isinstance(node, ast.List) else "set",
                combine(self.expr(x) for x in node.elts),
            )
        if isinstance(node, ast.Dict):
            return ("dict", combine(self.expr(x) for x in node.values))
        if isinstance(node, ast.Subscript):
            return self.index(node)
        if isinstance(node, ast.Call):
            return self.call(node)
        if isinstance(node, ast.BinOp):
            a, b = self.expr(node.left), self.expr(node.right)
            if isinstance(node.op, ast.Mult) and "num" in (a[0], b[0]):
                return b if a == INT else a
            if (
                isinstance(node.op, ast.Add)
                and a[0] in ("text", "list", "tuple")
                and a[0] == b[0]
            ):
                return a
            if a[0] == b[0] == "set":
                return a
            if (
                isinstance(node.op, (ast.FloorDiv, ast.Div, ast.Mod))
                and isinstance(node.right, ast.Constant)
                and node.right.value == 0
            ):
                self.bad["zero"] += 1
            if a != ANY and b != ANY:
                self.need(node.left, a, {"num"}, "combine")
                self.need(node.right, b, {"num"}, "combine")
            return INT if a == b == INT else ANY
        if isinstance(node, (ast.Compare, ast.BoolOp, ast.UnaryOp)):
            for sub in ast.iter_child_nodes(node):
                if isinstance(sub, ast.expr):
                    self.expr(sub)
            return INT
        if isinstance(node, ast.IfExp):
            self.expr(node.test)
            return join(self.expr(node.body), self.expr(node.orelse))
        if isinstance(
            node, (ast.ListComp, ast.GeneratorExp, ast.SetComp, ast.DictComp)
        ):
            before = self.env.copy()
            for g in node.generators:
                base = self.expr(g.iter)
                self.need(g.iter, base, SIZED, "iterable")
                self.bind(g.target, element(base))
                for guard in g.ifs:
                    self.expr(guard)
            if isinstance(node, ast.DictComp):
                self.expr(node.key)
                result = ("dict", self.expr(node.value))
            else:
                result = (
                    "set" if isinstance(node, ast.SetComp) else "list",
                    self.expr(node.elt),
                )
            self.env = before
            return result
        if isinstance(node, ast.Lambda):
            return FN
        return ANY

    def block(self, statements):
        for stmt in statements:
            if isinstance(stmt, ast.Assign):
                value = self.expr(stmt.value)
                for target in stmt.targets:
                    self.bind(target, value)
            elif isinstance(stmt, ast.AugAssign):
                a = self.expr(stmt.target)
                b = self.expr(stmt.value)
                if a == INT and b not in (ANY, INT):
                    self.need(stmt.value, b, {"num"}, "combine")
            elif isinstance(stmt, ast.Expr):
                self.expr(stmt.value)
            elif isinstance(stmt, ast.FunctionDef):
                self.env[stmt.name] = FN
            elif isinstance(stmt, ast.Return):
                self.outputs.append(self.expr(stmt.value))
            elif isinstance(stmt, (ast.If, ast.For, ast.While)):
                before = self.env.copy()
                if isinstance(stmt, ast.For):
                    seq = self.expr(stmt.iter)
                    self.need(stmt.iter, seq, SIZED, "iterable")
                    self.bind(stmt.target, element(seq))
                else:
                    self.expr(stmt.test)
                self.block(stmt.body)
                branch = self.env
                self.env = before.copy()
                self.block(stmt.orelse)
                self.env = {
                    name: join(branch[name], self.env[name])
                    for name in self.env
                    if name in branch
                }

    def vector(self):
        return [math.log1p(self.bad[name]) for name in FIELDS]

    def repairs(self, limit=5):
        attempts = 0
        for line, col, names in self.fix:
            for substitute in names:
                if attempts >= limit:
                    return
                attempts += 1
                tree = copy.deepcopy(self.tree)
                for node in ast.walk(tree):
                    if (
                        isinstance(node, ast.Name)
                        and isinstance(node.ctx, ast.Load)
                        and (node.lineno, node.col_offset) == (line, col)
                    ):
                        node.id = substitute
                        break
                else:
                    continue
                candidate = ast.unparse(tree)
                if clean(candidate):
                    try:
                        yield encode(candidate)[0]
                    except Invalid:
                        continue


def fit_penalty(records, problems):
    vectors = []
    for row, (_, _, tests, _) in zip(records, problems, strict=True):
        args, result = signature_examples(tests)
        vectors.append(Trace(row["answer"], args, result).vector())
    x = torch.tensor(vectors)
    delta = x[1::2] - x[::2]
    y = torch.tensor(
        [
            float(r["status"] in ("runtime", "timeout", "initialization"))
            for r in records[1::2]
        ]
    )
    # Pairwise regression attributes *new* runtime failures to changes in the trace.
    regularized = delta.T @ delta + 0.35 * torch.eye(delta.shape[1])
    weights = torch.linalg.solve(regularized, delta.T @ y).clamp(min=0, max=2)
    stats = {
        "pairs": len(y),
        "new_runtime_failures": int(y.sum()),
        "flagged_runtime": int(((delta @ weights > 0.25) & (y > 0)).sum()),
        "flagged_other": int(((delta @ weights > 0.25) & (y == 0)).sum()),
        "learned": {
            k: round(float(v), 5) for k, v in zip(FIELDS, weights, strict=True) if v > 0
        },
    }
    return weights.tolist(), stats


def risk(trace, weights):
    return sum(v * (0.15 + w) for v, w in zip(trace.vector(), weights, strict=True))
