"""Induce typed, reusable data flow edges from the original training ASTs.

Only a single assigned value may cross a cut. Reuse must occur on both
sides of the edge and survive iterative pruning by partner count. No
question, answer pair, exercise id, or complete function survives fitting.
"""

import ast
import math
import symtable
from collections import defaultdict
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .construct_projection import matrix, normalize, phrases, scale, vocabulary
from .construct_structure import code_shape
from .induction_codec import encode_arguments

LINK = "_flow_value"


class Substitute(ast.NodeTransformer):
    def __init__(self, name):
        self.name = name

    def visit_Name(self, node):
        if node.id == self.name:
            return ast.copy_location(ast.Name(id=LINK, ctx=node.ctx), node)
        return node


def project(block, name):
    stem = ast.Module(body=block, type_ignores=[])
    # Work on a new tree; AST contexts in overlapping split points are shared.
    renamed = Substitute(name).visit(ast.parse(ast.unparse(stem)))
    return ast.unparse(renamed)


def exports(block):
    """Require an unconditional top-level assignment before the cut."""
    visible = set()
    for stmt in block:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    visible.add(target.id)
    return visible


def imports(block):
    """Collect externally read names, including comprehensions and closures."""
    text = "def _consume():\n" + indent(ast.unparse(ast.Module(body=block, type_ignores=[])))
    root = symtable.symtable(text, "<dataflow>", "exec").get_children()[0]
    todo = [root]
    refs = set()
    while todo:
        scope = todo.pop()
        refs.update(
            sym.get_name() for sym in scope.get_symbols() if sym.is_referenced() and sym.is_global()
        )
        todo.extend(scope.get_children())
    return refs


def indent(text):
    return "\n".join("    " + line for line in text.split("\n"))


@dataclass(frozen=True, order=True)
class Edge:
    emit: str
    accept: str

    def materialize(self):
        return self.emit + "\n" + indent(self.accept)


def edges(program):
    canonical = encode_arguments(program)
    if canonical is None or LINK in canonical:
        return
    tree = ast.parse(canonical)
    if len(tree.body) != 1:
        return
    fn = tree.body[0]
    seq = fn.body
    if not isinstance(seq[-1], ast.Return):
        return
    # Search over whole statements, including conditional logic in either span.
    import builtins

    builtin_names = set(dir(builtins))
    for p in range(1, len(seq)):
        if isinstance(seq[p - 1], (ast.Return, ast.Raise)):
            continue
        names = exports(seq[:p])
        if not names:
            continue
        try:
            free = imports(seq[p:])
        except SyntaxError:
            # A nested nonlocal target has lost its surrounding scope.
            continue
        if len(free - builtin_names) != 1:
            continue
        name = next(iter(free - builtin_names))
        if name not in names:
            continue
        # Renaming shadowed arguments can invalidate an otherwise legal closure.
        # Decline ambiguous cuts instead of silently changing their semantics.
        if any(
            (isinstance(n, ast.arg) and n.arg == name)
            or (isinstance(n, ast.FunctionDef) and n.name == name)
            or (isinstance(n, (ast.Global, ast.Nonlocal)) and name in n.names)
            for n in ast.walk(fn)
        ):
            continue
        prefix = ast.parse(canonical).body[0]
        prefix.body = prefix.body[:p]
        yield Edge(project([prefix], name), project(seq[p:], name))


def prune(graph, support):
    """Find the bipartite k-core. Multiplicity of one demonstration is irrelevant."""
    if support < 2:
        raise ValueError("need distinct support on both sides")
    graph = set(graph)
    while True:
        left, right = defaultdict(set), defaultdict(set)
        for e in graph:
            left[e.emit].add(e.accept)
            right[e.accept].add(e.emit)
        keep = {e for e in graph if min(len(left[e.emit]), len(right[e.accept])) >= support}
        if len(keep) == len(graph):
            return graph, left, right
        graph = keep


def induce(pool, support=3):
    active, left, right = prune((e for options in pool.values() for e in options), support)

    def score(e):
        a, b = len(left[e.emit]), len(right[e.accept])
        return min(a, b), a * b, -abs(len(e.emit) - len(e.accept)), e

    # Recheck that partners really survive after resolving ambiguous cuts.
    while active:
        choice = {
            src: max(candidates, key=score)
            for src, options in pool.items()
            if (candidates := active.intersection(options))
        }
        graph, left, right = prune(choice.values(), support)
        if graph == active:
            return choice
        active = graph
    return {}


@dataclass
class Slots:
    lexicon: dict
    producers: list
    consumers: list
    scale: torch.Tensor
    weights: torch.Tensor
    gate: float = 0.0

    def read(self, texts):
        x = normalize(matrix([phrases(s) for s in texts], self.lexicon), self.scale)
        scores = x @ self.weights
        a, b = scores.split([len(self.producers), len(self.consumers)], dim=1)
        for l, r in zip(a, b, strict=True):
            lv, li = torch.topk(l, 2)
            rv, ri = torch.topk(r, 2)
            margin = min(float(lv[0] - lv[1]), float(rv[0] - rv[1]))
            edge = Edge(self.producers[int(li[0])], self.consumers[int(ri[0])])
            yield edge, margin

    def generate(self, texts):
        for edge, score in self.read(texts):
            source = edge.materialize()
            valid = score >= self.gate and code_shape(source).valid
            yield source if valid else None, score


def fit(samples):
    q, labels = zip(*samples, strict=True)
    grams = [phrases(text) for text in q]
    vocab = vocabulary(grams, 8192)
    x = matrix(grams, vocab)
    sx = scale(x)
    x = normalize(x, sx)
    a = sorted({e.emit for e in labels})
    b = sorted({e.accept for e in labels})
    y = torch.cat(
        [
            F.one_hot(torch.tensor([a.index(e.emit) for e in labels]), len(a)),
            F.one_hot(torch.tensor([b.index(e.accept) for e in labels]), len(b)),
        ],
        dim=1,
    ).float()
    # Dual ridge solution. Addresses are local continuous weights only.
    gram = x @ x.T
    gram.diagonal().add_(0.05)
    weights = x.T @ torch.cholesky_solve(y, torch.linalg.cholesky(gram))
    if not torch.isfinite(weights).all():
        raise ArithmeticError("invalid fit")
    return Slots(vocab, a, b, sx, weights)


def threshold(scored):
    """Maximise balanced recall of correct in-domain programs and out-of-domain rejection."""
    pos = sum(p for _, p, c in scored)
    neg = len(scored) - pos
    if not pos or not neg:
        raise ValueError("missing calibration group")
    # Reject OOD inputs and incorrect high-confidence in-domain predictions.
    remaining = sum(c for _, _, c in scored)
    rejected = 0
    quality = remaining / pos
    selected = 0.0
    by_score = defaultdict(list)
    for margin, in_class, correct in scored:
        by_score[margin].append((in_class, correct))
    for m in sorted(by_score):
        for inp, ok in by_score[m]:
            rejected += int(not inp)
            remaining -= int(ok)
        value = remaining / pos + rejected / neg
        if value > quality:
            quality, selected = value, math.nextafter(m, math.inf)
    return selected
