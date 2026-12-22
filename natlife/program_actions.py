"""Bidirectional AST transitions with lexical slots and conservative local checks.

A policy sees only a syntactic slot, its immediate field, and a legality test.
One transition constructs one node (operator and arity are labels), binds a
single identifier, or closes a statement list. No source is executed here.
"""

import ast
from dataclasses import dataclass, field

from .construct_flow import read_before_write
from .induction_codec import ARGS

BUILTINS = frozenset(
    [
        "abs",
        "all",
        "any",
        "bool",
        "dict",
        "divmod",
        "enumerate",
        "float",
        "frozenset",
        "int",
        "iter",
        "len",
        "list",
        "map",
        "max",
        "min",
        "ord",
        "range",
        "reversed",
        "set",
        "sorted",
        "str",
        "sum",
        "tuple",
        "zip",
    ]
)
IMPORTS = {
    "bisect": {"bisect_left", "bisect_right", "insort"},
    "collections": {"Counter", "defaultdict", "deque"},
    "functools": {"lru_cache"},
    "heapq": {"heappop", "heappush", "nsmallest"},
    "itertools": {"accumulate", "groupby"},
}
OPS = {
    cls.__name__: cls
    for base in (ast.operator, ast.cmpop, ast.unaryop, ast.boolop)
    for cls in base.__subclasses__()
}
RETURNS = {
    **dict.fromkeys(
        [
            "len",
            "ord",
            "abs",
            "int",
            "float",
            "sum",
            "bool",
            "all",
            "any",
            "bisect_left",
            "bisect_right",
        ],
        "num",
    ),
    **dict.fromkeys(("list", "sorted", "nsmallest"), "list"),
    **dict.fromkeys(("dict", "Counter", "defaultdict"), "dict"),
    **dict.fromkeys(("range", "reversed", "enumerate", "zip", "iter", "map"), "iter"),
    "set": "set",
    "frozenset": "set",
    "str": "text",
    "tuple": "tuple",
    "deque": "deque",
}
WANTS = {
    "iter": {"list", "tuple", "text", "deque", "set", "dict", "iter"},
    "index": {"list", "tuple", "text", "deque", "dict", "iter"},
    "mutable": {"list", "deque", "dict"},
    "num": {"num"},
    "fn": {"fn"},
    "push": {"list", "deque"},
    "deque": {"deque"},
    "dict": {"dict"},
    "set": {"set"},
}
RECEIVER = {
    "append": "push",
    "appendleft": "deque",
    "popleft": "deque",
    "extend": "push",
    "get": "dict",
    "items": "dict",
    "setdefault": "dict",
    "values": "dict",
    "add": "set",
}
STOP = ("stop",)


class Invalid(ValueError):
    """An unsupported tree or illegal partial derivation."""


def require(condition, message):
    if not condition:
        raise Invalid(message)


def literal(value):
    if type(value) in (bool, int, float):
        return "num"
    if isinstance(value, str):
        return "text"
    return "null" if value is None else "unknown"


def binary_ok(kind, left, right):
    """Reject clear conflicts, retaining polymorphic operations on unknowns."""
    if "unknown" in (left, right):
        return True
    if left == right == "num":
        return True
    if left == right == "set":
        return kind in ("Sub", "BitAnd", "BitOr", "BitXor")
    if left == right == "dict" and kind == "BitOr":
        return True
    if left == "text" and kind == "Mod":
        return True
    sequences = {"list", "tuple", "text", "deque"}
    if kind == "Mult" and "num" in (left, right):
        return left in sequences or right in sequences
    return kind == "Add" and left == right and left in sequences


@dataclass
class Frame:
    names: dict = field(default_factory=dict)
    nonlocal_names: set = field(default_factory=set)
    locals: int = 0
    loops: int = 0


def shape(tok, live):
    op, *args = tok
    if op == "load":
        return live.get(args[0], "unknown")
    if op == "literal":
        return args[0]
    if op == "builtin":
        return RETURNS.get(args[0], "unknown")
    if op in ("compare", "unary"):
        return "num"
    if op in ("lambda", "external"):
        return "fn"
    if op in ("List", "Tuple", "Dict", "Set"):
        return op.lower()
    if op == "comp":
        return "iter" if args[0] == "GeneratorExp" else args[0][:-4].lower()
    return "unknown"


def expression(node, resolve):
    """Only local node attributes enter action labels. Child trees never do."""
    if node is None:
        return None
    if isinstance(node, ast.Name):
        name = resolve(node.id)
        return ("load", name) if name else ("external", node.id)
    if isinstance(node, ast.Constant):
        require(type(node.value) in (type(None), int, bool, float, str), "literal type")
        return "literal", literal(node.value), repr(node.value)
    if isinstance(node, ast.Call):
        keys = tuple(k.arg for k in node.keywords)
        require(None not in keys, "keyword unpack")
        if isinstance(node.func, ast.Name) and not resolve(node.func.id):
            return "builtin", node.func.id, len(node.args), keys
        if isinstance(node.func, ast.Attribute):
            return "method", node.func.attr, len(node.args), keys
        return "call", len(node.args), keys
    if isinstance(node, ast.Attribute):
        return "attr", node.attr
    if isinstance(node, ast.Subscript):
        return ("at",)
    if isinstance(node, ast.Slice):
        return "slice", tuple(
            x is not None for x in (node.lower, node.upper, node.step)
        )
    if isinstance(node, ast.BinOp):
        return ("bin",)
    if isinstance(node, ast.BoolOp):
        return "bool", type(node.op).__name__, len(node.values)
    if isinstance(node, ast.Compare):
        return "compare", len(node.ops)
    if isinstance(node, ast.UnaryOp):
        return "unary", type(node.op).__name__
    if isinstance(node, ast.IfExp):
        return ("choice",)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return type(node).__name__, len(node.elts)
    if isinstance(node, ast.Dict):
        require(None not in node.keys, "dict expansion")
        return "Dict", len(node.keys)
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
        require(not any(g.is_async for g in node.generators), "async iteration")
        return "comp", type(node).__name__, tuple(len(g.ifs) for g in node.generators)
    if isinstance(node, ast.Lambda):
        return "lambda", arity(node)
    if isinstance(node, ast.Starred):
        return ("star",)
    if isinstance(node, ast.Yield):
        return ("yield",)
    raise Invalid("unsupported expression " + type(node).__name__)


def arity(node):
    args = node.args
    require(
        not any(
            (
                args.posonlyargs,
                args.vararg,
                args.kwarg,
                args.kwonlyargs,
                args.defaults,
                args.kw_defaults,
                any(a.annotation for a in args.args),
            )
        ),
        "signature",
    )
    return len(args.args)


def statement(node):
    if isinstance(node, ast.Assign):
        return "assign", len(node.targets)
    if isinstance(node, ast.AugAssign):
        return "aug", type(node.op).__name__
    if isinstance(node, ast.Return):
        return "return", node.value is not None
    if isinstance(node, (ast.If, ast.For, ast.While)):
        return type(node).__name__, bool(node.orelse)
    if isinstance(node, (ast.Expr, ast.Break, ast.Continue)):
        return (type(node).__name__,)
    if isinstance(node, ast.FunctionDef):
        require(
            not node.returns and not getattr(node, "type_params", ()), "annotations"
        )
        return "def", arity(node), len(node.decorator_list)
    if isinstance(node, ast.Nonlocal):
        return "nonlocal", len(node.names)
    if isinstance(node, ast.Delete):
        return "delete", len(node.targets)
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        require(not any(n.asname for n in node.names), "import alias")
        if isinstance(node, ast.ImportFrom):
            require(node.level == 0, "relative import")
        return "import", getattr(node, "module", ""), tuple(n.name for n in node.names)
    raise Invalid("unsupported statement " + type(node).__name__)


class Grammar:
    def __init__(self, policy=None, limit=420):
        self.policy = policy
        self.limit = limit
        self.events = []
        self.frames = []
        self.live = {}

    def step(self, slot, tag, truth, allowed=lambda action: True):
        require(len(self.events) < self.limit, "action limit")
        action = truth if self.policy is None else self.policy(slot, tag, allowed)
        require(
            action is not None and allowed(action), f"illegal {slot}.{tag} {action}"
        )
        self.events.append((slot, tag, action))
        return action

    @property
    def frame(self):
        return self.frames[-1]

    def lookup(self, word):
        for frame in reversed(self.frames):
            if word in frame.names:
                return frame.names[word]
        return None

    def enter(self, node, count):
        require(len(self.frames) < 7, "scope depth")
        self.frames.append(Frame())
        args = []
        for i in range(count):
            name = f"a{len(self.frames) - 1}_{i}"
            original = node.args.args[i].arg if node else name
            require(original not in self.frame.names, "duplicate parameter")
            self.frame.names[original] = name
            self.live[name] = "unknown"
            args.append(ast.arg(arg=name))
        return ast.arguments(
            posonlyargs=[], args=args, kwonlyargs=[], kw_defaults=[], defaults=[]
        )

    def start(self, node=None):
        observed = ("root", arity(node)) if node else None
        _, count = self.step(
            "root", "solve", observed, lambda a: a[0] == "root" and 1 <= a[1] <= ARGS
        )
        args = self.enter(node, count)
        body = self.block(node.body if node else None, "solve")
        require(self.returns(body), "no return in solve")
        fn = ast.FunctionDef(
            name="solve", args=args, body=body, decorator_list=[], type_params=[]
        )
        return ast.unparse(ast.fix_missing_locations(fn))

    def bind(self, word, role, value="unknown", mode="set"):
        frame = self.frame
        observed = None
        if word is not None:
            name = frame.names.get(word)
            if word in frame.nonlocal_names:
                name = self.lookup(word)
            observed = ("write", name) if name else ("new",)

        def allowed(a):
            if a[0] == "new":
                return mode != "update" and frame.locals < 40
            if a[0] != "write" or mode == "fresh":
                return False
            name = a[1]
            writable = name in frame.names.values() or any(
                self.lookup(k) == name for k in frame.nonlocal_names
            )
            return writable and (mode != "update" or name in self.live)

        action = self.step("name", role, observed, allowed)
        if action[0] == "new":
            name = f"v{len(self.frames) - 1}_{frame.locals}"
            frame.locals += 1
            frame.names[word if word is not None else name] = name
        else:
            name = action[1]
        if mode != "update":
            self.live[name] = value
        return name

    def target(self, node, role, value="unknown", mode="set"):
        if node is None:
            observed = None
        elif isinstance(node, ast.Name):
            observed = ("name",)
        elif isinstance(node, ast.Subscript):
            observed = ("put",)
        elif isinstance(node, (ast.List, ast.Tuple)):
            observed = ("unpack", type(node).__name__, len(node.elts))
        else:
            raise Invalid("unknown target")
        action = self.step(
            "target",
            role,
            observed,
            lambda a: (
                a[0] == "put"
                or (
                    mode != "delete"
                    and (a[0] == "name" or (mode == "set" and a[0] == "unpack"))
                )
            ),
        )
        if action[0] == "name":
            return ast.Name(
                id=self.bind(node.id if node else None, role, value, mode),
                ctx=ast.Store(),
            )
        if action[0] == "put":
            base = self.expr(node.value if node else None, "write.base", "mutable")
            key = self.expr(node.slice if node else None, "slice")
            return ast.Subscript(
                value=base,
                slice=key,
                ctx=ast.Del() if mode == "delete" else ast.Store(),
            )
        parts = [
            self.target(node.elts[j] if node else None, "unpack")
            for j in range(action[2])
        ]
        return getattr(ast, action[1])(elts=parts, ctx=ast.Store())

    def legal_expr(self, action, tag, want):
        op = action[0]
        if op == "load" and action[1] not in self.live:
            return False
        if op in ("external", "builtin"):
            name = action[1]
            if name not in BUILTINS and self.live.get(name) != "import":
                return False
        if (
            op in ("method", "attr")
            and action[1].startswith("_")
            and action[1] != "__getitem__"
        ):
            return False
        if op == "slice" and tag != "slice":
            return False
        if (
            op == "star"
            and tag not in ("Tuple", "List", "Set")
            and not tag.startswith("arg.")
        ):
            return False
        if op == "yield" and (tag != "effect" or len(self.frames) == 1):
            return False
        if tag == "effect" and op not in ("yield", "method", "builtin", "call"):
            return False
        typ = shape(action, self.live)
        return not want or typ == "unknown" or typ in WANTS[want]

    def expr(self, node, tag, want=None):
        action = self.step(
            "expr",
            tag,
            expression(node, self.lookup),
            lambda a: self.legal_expr(a, tag, want),
        )
        op = action[0]

        def child(attr, where, required=None):
            return self.expr(getattr(node, attr) if node else None, where, required)

        def many(attr, count, where):
            return [
                self.expr(getattr(node, attr)[j] if node else None, where)
                for j in range(count)
            ]

        if op in ("load", "external"):
            return ast.Name(id=action[1], ctx=ast.Load())
        if op == "literal":
            value = ast.parse(action[2], mode="eval").body
            require(
                isinstance(value, ast.Constant) and literal(value.value) == action[1],
                "literal",
            )
            return value
        if op in ("builtin", "method", "call"):
            if op == "call":
                func = child("func", "callee", "fn")
            elif op == "builtin":
                func = ast.Name(id=action[1], ctx=ast.Load())
            else:
                recv = self.expr(
                    node.func.value if node else None,
                    "." + action[1],
                    RECEIVER.get(action[1]),
                )
                func = ast.Attribute(value=recv, attr=action[1], ctx=ast.Load())
            count, keys = action[-2:]
            name = action[1] if op != "call" else "call"
            args = []
            for j in range(count):
                need = (
                    "num"
                    if name == "range"
                    else "iter"
                    if name
                    in (
                        "len",
                        "reversed",
                        "enumerate",
                        "sorted",
                        "sum",
                        "zip",
                        "list",
                        "set",
                    )
                    and (j == 0 or name == "zip")
                    else None
                )
                args.append(
                    self.expr(node.args[j] if node else None, f"arg.{name}.{j}", need)
                )
            keyargs = [
                ast.keyword(
                    arg=key,
                    value=self.expr(
                        node.keywords[i].value if node else None, "kw." + key
                    ),
                )
                for i, key in enumerate(keys)
            ]
            return ast.Call(func=func, args=args, keywords=keyargs)
        if op == "at":
            return ast.Subscript(
                value=child("value", "read.base", "index"),
                slice=child("slice", "slice"),
                ctx=ast.Load(),
            )
        if op == "attr":
            return ast.Attribute(
                value=child("value", "attr"), attr=action[1], ctx=ast.Load()
            )
        if op == "slice":
            pieces = [
                child(k, k) if used else None
                for k, used in zip(("lower", "upper", "step"), action[1], strict=True)
            ]
            return ast.Slice(lower=pieces[0], upper=pieces[1], step=pieces[2])
        if op == "bin":
            left_index = len(self.events)
            left = child("left", "binary.left")
            right_index = len(self.events)
            right = child("right", "binary.right")
            left_type = shape(self.events[left_index][2], self.live)
            right_type = shape(self.events[right_index][2], self.live)
            observed = ("op", type(node.op).__name__) if node else None
            _, kind = self.step(
                "math",
                tag,
                observed,
                lambda a: (
                    a[0] == "op"
                    and issubclass(OPS[a[1]], ast.operator)
                    and binary_ok(a[1], left_type, right_type)
                ),
            )
            return ast.BinOp(left=left, op=OPS[kind](), right=right)
        if op == "unary":
            return ast.UnaryOp(op=OPS[action[1]](), operand=child("operand", action[1]))
        if op == "bool":
            return ast.BoolOp(
                op=OPS[action[1]](), values=many("values", action[2], action[1])
            )
        if op == "compare":
            left = child("left", "cmp.left")
            others, ops = [], []
            for i in range(action[1]):
                others.append(
                    self.expr(node.comparators[i] if node else None, "cmp.right")
                )
                observed = ("relation", type(node.ops[i]).__name__) if node else None
                _, kind = self.step(
                    "compare",
                    tag,
                    observed,
                    lambda a: a[0] == "relation" and issubclass(OPS[a[1]], ast.cmpop),
                )
                ops.append(OPS[kind]())
            return ast.Compare(left=left, ops=ops, comparators=others)
        if op == "choice":
            return ast.IfExp(
                test=child("test", "cond"),
                body=child("body", "yes"),
                orelse=child("orelse", "no"),
            )
        if op in ("List", "Tuple", "Set"):
            kw = {} if op == "Set" else {"ctx": ast.Load()}
            return getattr(ast, op)(elts=many("elts", action[1], op), **kw)
        if op == "Dict":
            return ast.Dict(
                keys=many("keys", action[1], "key"),
                values=many("values", action[1], "value"),
            )
        if op == "lambda":
            before = self.live.copy()
            args = self.enter(node, action[1])
            body = child("body", "lambda")
            self.frames.pop()
            self.live = before
            return ast.Lambda(args=args, body=body)
        if op == "comp":
            before = self.live.copy()
            parts = []
            # Python evaluates the outermost iterable before entering the comprehension.
            for i, filters in enumerate(action[2]):
                item = node.generators[i] if node else None
                seq = self.expr(item.iter if item else None, "comp.iter", "iter")
                if not i:
                    self.enter(None, 0)
                target = self.target(item.target if item else None, "comp.bind")
                guards = [
                    self.expr(item.ifs[j] if item else None, "comp.if")
                    for j in range(filters)
                ]
                parts.append(
                    ast.comprehension(target=target, iter=seq, ifs=guards, is_async=0)
                )
            output = (
                {"key": child("key", "key"), "value": child("value", "value")}
                if action[1] == "DictComp"
                else {"elt": child("elt", "item")}
            )
            self.frames.pop()
            self.live = before
            return getattr(ast, action[1])(generators=parts, **output)
        if op == "yield":
            return ast.Yield(value=child("value", "yield"))
        if op == "star":
            return ast.Starred(value=child("value", "unpack", "iter"), ctx=ast.Load())
        raise Invalid("unknown expression")

    @staticmethod
    def returns(body):
        for statement_node in body:
            if isinstance(statement_node, ast.Return):
                return True
            if isinstance(
                statement_node, (ast.If, ast.While, ast.For)
            ) and Grammar.returns(statement_node.body + statement_node.orelse):
                return True
        return False

    def block(self, nodes, scope):
        body = []
        terminal = ("return", "Break", "Continue")
        while True:
            src = None if nodes is None or len(body) >= len(nodes) else nodes[len(body)]
            truth = None if nodes is None else statement(src) if src else STOP

            def legal(a):
                if a == STOP:
                    if scope == "solve":
                        return self.returns(body)
                    return bool(body)
                if body and isinstance(body[-1], (ast.Continue, ast.Break, ast.Return)):
                    return False
                if a[0] in terminal[1:]:
                    return self.frame.loops > 0
                if a[0] == "nonlocal":
                    return len(self.frames) > 1
                if a[0] == "return" and len(self.frames) == 1:
                    return a[1]
                if a[0] == "import":
                    return (
                        set(a[2]) <= IMPORTS.get(a[1], set())
                        if a[1]
                        else a[2] == ("heapq",)
                    )
                return True

            a = self.step("stmt", scope + (".next" if body else ".first"), truth, legal)
            if a == STOP:
                return body
            body.append(self.stmt(a, src))

    def stmt(self, a, node):
        op = a[0]
        if op == "import":
            names = [ast.alias(name=n) for n in a[2]]
            self.live.update(dict.fromkeys(a[2], "import"))
            return (
                ast.ImportFrom(module=a[1], names=names, level=0)
                if a[1]
                else ast.Import(names=names)
            )
        if op == "assign":
            first = len(self.events)
            value = self.expr(node.value if node else None, "rhs")
            typ = shape(self.events[first][2], self.live)
            targets = [
                self.target(node.targets[j] if node else None, "assign", typ)
                for j in range(a[1])
            ]
            return ast.Assign(targets=targets, value=value)
        if op == "aug":
            return ast.AugAssign(
                target=self.target(node.target if node else None, "aug", mode="update"),
                op=OPS[a[1]](),
                value=self.expr(node.value if node else None, "update"),
            )
        if op == "delete":
            return ast.Delete(
                targets=[
                    self.target(node.targets[j] if node else None, "del", mode="delete")
                    for j in range(a[1])
                ]
            )
        if op == "Expr":
            return ast.Expr(value=self.expr(node.value if node else None, "effect"))
        if op == "return":
            return ast.Return(
                value=self.expr(node.value if node else None, "result")
                if a[1]
                else None
            )
        if op in ("Break", "Continue"):
            return getattr(ast, op)()
        if op == "def":
            decorators = [
                self.expr(node.decorator_list[i] if node else None, "decorator")
                for i in range(a[2])
            ]
            name = self.bind(node.name if node else None, "def", "fn", mode="fresh")
            before = self.live.copy()
            args = self.enter(node, a[1])
            body = self.block(node.body if node else None, "def")
            self.frames.pop()
            self.live = before
            return ast.FunctionDef(
                name=name,
                args=args,
                body=body,
                decorator_list=decorators,
                type_params=[],
            )
        if op == "nonlocal":
            names = []
            for i in range(a[1]):
                old = node.names[i] if node else None
                origin = ("outer", self.lookup(old)) if old else None
                outer = {v for frame in self.frames[:-1] for v in frame.names.values()}
                _, name = self.step(
                    "outer",
                    "nonlocal",
                    origin,
                    lambda tok, outer=outer: (
                        tok[0] == "outer"
                        and tok[1] in self.live
                        and tok[1] in outer
                        and tok[1] not in names
                    ),
                )
                self.frame.nonlocal_names.add(old or name)
                names.append(name)
            return ast.Nonlocal(names=names)
        if op not in ("If", "While", "For"):
            raise Invalid("unknown statement")
        before = self.live.copy()
        if op == "For":
            seq = self.expr(node.iter if node else None, "iter", "iter")
            target = self.target(node.target if node else None, "for")
            kw = {"target": target, "iter": seq}
        else:
            kw = {"test": self.expr(node.test if node else None, op + ".test")}
        loop = int(op != "If")
        self.frame.loops += loop
        body = self.block(node.body if node else None, op)
        self.frame.loops -= loop
        left, self.live = self.live, before.copy()
        other = self.block(node.orelse if node else None, "else") if a[1] else []
        if loop:
            self.live = before
        else:
            # Only names defined on every continuing branch are definitely available.
            exit_nodes = (ast.Return, ast.Break, ast.Continue)
            if other and isinstance(other[-1], exit_nodes):
                self.live = left
            elif not isinstance(body[-1], exit_nodes):
                self.live = {
                    k: v if v == left[k] else "unknown"
                    for k, v in self.live.items()
                    if k in left
                }
        return getattr(ast, op)(body=body, orelse=other, **kw)


def encode(source):
    tree = ast.parse(source)
    require(
        len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef),
        "single function",
    )
    node = tree.body[0]
    require(
        node.name == "solve"
        and not node.decorator_list
        and not node.returns
        and not getattr(node, "type_params", ()),
        "entry point",
    )
    require(not read_before_write(source), "read before local assignment")
    grammar = Grammar()
    canonical = grammar.start(node)
    return canonical, tuple(grammar.events)


def replay(events):
    """Replay observations without access to the source, checking every slot."""
    steps = iter(events)

    def policy(slot, tag, allowed):
        event = next(steps, None)
        require(
            event is not None and event[:2] == (slot, tag), "changed slot or truncation"
        )
        return event[2]

    answer = Grammar(policy).start()
    require(next(steps, None) is None, "trailing actions")
    return answer
