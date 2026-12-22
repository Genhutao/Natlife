"""Learn expression substitutions from one-hole contrasts in training programs.

No reference implementations or task catalogues are imported by the model.
Everything here, including candidate checks, runs on text or syntax trees.
"""

import ast
import symtable
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache

import torch

from .compositional_trajectory import (
    decode,
    induce,
    instructions,
    learn_projection,
    project,
)
from .construct_eval import clean
from .induction_codec import ARGS, signature
from .program_provenance import fingerprint


class Rename(ast.NodeTransformer):
    def __init__(self, names):
        self.names = names

    def visit_Name(self, node):
        return ast.Name(id=self.names.get(node.id, node.id), ctx=node.ctx)


def renamed(text, names):
    if not names:
        return text
    tree = ast.parse(text, mode="eval")
    return ast.unparse(Rename(names).visit(tree))


@lru_cache(maxsize=2048)
def dependencies(text):
    """Track free reads, excluding comprehension/lambda bindings and builtins."""
    from .construct_structure import BUILTINS

    todo = [symtable.symtable(text, "<expression>", "eval")]
    result = set()
    while todo:
        table = todo.pop()
        todo.extend(table.get_children())
        for symbol in table.get_symbols():
            if symbol.is_referenced() and symbol.is_global() and symbol.get_name() not in BUILTINS:
                result.add(symbol.get_name())
    return frozenset(result)


@dataclass(frozen=True)
class Site:
    line: int
    kind: str
    left: str
    value: str
    right: str
    bindings: tuple

    def key(self, graph):
        return graph, self.kind, self.left, self.right

    def render(self, value):
        reverse = {role: name for name, role in self.bindings}
        return self.left + renamed(value, reverse) + self.right


def sites(source):
    """Find single-line expressions. Loop roles are lexical, not name matches."""
    tree = ast.parse(source)
    lines = source.splitlines()
    parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    if "_loop_role_" in source:
        return

    def make(kind, start, end):
        if start.lineno != end.end_lineno:
            return
        line = lines[start.lineno - 1].encode("utf8")
        left, value, right = (
            line[: start.col_offset].decode("utf8"),
            line[start.col_offset : end.end_col_offset].decode("utf8"),
            line[end.end_col_offset :].decode("utf8"),
        )
        roles = {}
        node = end
        while node in parents:
            parent = parents[node]
            if isinstance(parent, (ast.FunctionDef, ast.Lambda)):
                break
            if isinstance(parent, ast.For) and node in parent.body:
                if isinstance(parent.target, ast.Name):
                    roles.setdefault(parent.target.id, "_loop_role_" + str(len(roles)))
            node = parent
        try:
            expr = ast.parse(value, mode="eval")
        except SyntaxError:
            return
        for node in ast.walk(expr):
            if isinstance(node, (ast.NamedExpr, ast.Await, ast.Yield, ast.YieldFrom)):
                return
            if isinstance(node, ast.arg) and node.arg in roles:
                return
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id in roles:
                return
        yield Site(start.lineno - 1, kind, left, renamed(value, roles), right, tuple(roles.items()))

    for node in ast.walk(tree):
        if isinstance(node, (ast.If, ast.While)):
            terms = node.test.values if isinstance(node.test, ast.BoolOp) else [node.test]
            for test in terms:
                yield from make("test", test, test)
        elif isinstance(node, ast.Return) and node.value is not None:
            yield from make("return", node.value, node.value)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            parent = parents.get(node)
            if isinstance(parent, ast.BinOp) and isinstance(parent.op, (ast.Add, ast.Sub)):
                continue
            # Keep the accumulator and its leading plus intact. A score such
            # as x+y-z is a contiguous suffix of the left-associated sum.
            head = node
            while isinstance(head.left, ast.BinOp) and isinstance(head.left.op, (ast.Add, ast.Sub)):
                head = head.left
            if isinstance(head.op, ast.Add):
                yield from make("addend", head.right, node)


def contrasts(graph_id, table):
    """Two alternatives must have the *same entire program* outside the hole."""
    grouped = defaultdict(lambda: defaultdict(dict))
    for path, texts in sorted(table.items()):
        lines = [line for line, _ in path]
        source = "\n".join(lines)
        for site in sites(source):
            rest = fingerprint("\n".join(lines[: site.line] + [""] + lines[site.line + 1 :]))
            grouped[site.key(graph_id)][rest][site.value] = texts
    result = {}
    for key, contexts in grouped.items():
        groups = [row for row in contexts.values() if len(row) >= 2]
        support = Counter(value for row in groups for value in row)
        keep = {v for v, n in support.items() if n >= 2}
        groups = [{k: v for k, v in row.items() if k in keep} for row in groups]
        groups = [row for row in groups if len(row) >= 2]
        if len(groups) >= 2:
            result[key] = groups
    return result


def index_ranks(values):
    """Separate e.g. linear score arrays from matrices using observed read depth."""
    ranks = Counter()
    for value in values:
        for node in ast.walk(ast.parse(value, mode="eval")):
            depth = 0
            while isinstance(node, ast.Subscript):
                depth += 1
                node = node.value
            if depth and isinstance(node, ast.Name) and node.id in dependencies(value):
                ranks[node.id] = max(ranks[node.id], depth)
    return ranks


def components(cells):
    """Share alternatives only across sites with an observed, nonconstant bridge."""
    index = defaultdict(set)
    options = {}
    for key, groups in cells.items():
        values = {v for row in groups for v in row}
        options[key] = values
        for value in values:
            if dependencies(value):
                index[key[1], value].add(key)
    ranks = {key: index_ranks(values) for key, values in options.items()}
    remaining = set(cells)
    while remaining:
        todo = [min(remaining)]
        part = []
        while todo:
            key = todo.pop()
            if key not in remaining:
                continue
            remaining.remove(key)
            part.append(key)
            for value in sorted(options[key]):
                for other in sorted(index[key[1], value] & remaining):
                    shared = ranks[key].keys() & ranks[other].keys()
                    if all(ranks[key][name] == ranks[other][name] for name in shared):
                        todo.append(other)
        yield sorted(part)


def phrases(text, width):
    if width == 0:
        from .construct_projection import phrases as counts

        return counts(text)
    symbols = "".join(text.lower().split())
    return {
        symbols[i : i + n]: float(n) for n in range(2, width + 1) for i in range(len(symbols) - n + 1)
    }


def contrast_weights(rows, width):
    """Estimate text evidence by subtracting the mean within each aligned set.

    All words identifying fixed parts of an algorithm thus cancel before
    pooling observations across contexts or algorithms.
    """
    counts = Counter()
    weights = defaultdict(Counter)
    for group in rows:
        vectors = {}
        mean = Counter()
        for value, prompts in group.items():
            vector = Counter()
            for question in prompts:
                vector.update(phrases(question, width))
            vector = {k: v / len(prompts) for k, v in vector.items()}
            vectors[value] = vector
            mean.update(vector)
        for value, vector in vectors.items():
            counts[value] += 1
            weights[value].update(vector)
            weights[value].subtract({k: v / len(group) for k, v in mean.items()})
    result = {}
    for value in sorted(weights):
        vector = {k: v / counts[value] for k, v in weights[value].items() if abs(v) > 1e-6}
        norm = sum(v * v for v in vector.values()) ** 0.5 or 1
        result[value] = {k: v / norm for k, v in vector.items()}
    return result


def fit_heads(cells, width=8):
    weights, site_map = [], {}
    for part in components(cells):
        if len({key[0] for key in part}) < 2:
            continue
        rows = [row for key in part for row in cells[key]]
        coefficients = contrast_weights(rows, width)
        for key in part:
            local = sorted({value for row in cells[key] for value in row})
            site_map[key] = len(weights), local
        weights.append(coefficients)
    return dict(weights=weights, sites=site_map, width=width)


def revise(heads, source, graph_id, text, *, share):
    """One static decoding pass. Never evaluate the generated program here."""
    features = phrases(text, heads["width"])
    lines = source.splitlines()
    proposals = []
    for site in sites(source):
        binding = heads["sites"].get(site.key(graph_id))
        if not binding:
            continue
        index, local = binding
        if site.value not in local:
            continue
        options = heads["weights"][index]
        allowed = set().union(*(dependencies(v) for v in local))
        allowed.update(role for _, role in site.bindings)
        allowed.update(arg.arg for arg in ast.parse(source).body[0].args.args)
        scores = {}
        for value, vector in options.items():
            if (share or value in local) and dependencies(value) <= allowed:
                scores[value] = sum(features.get(k, 0) * v for k, v in vector.items())
        if len(scores) < 2:
            continue
        best = max(scores, key=scores.get)
        margin = scores[best] - scores[site.value]
        if margin > 1e-6:
            proposals.append((margin, site, best, best not in local))
    changed = set()
    imported = 0
    for _, site, best, cross in sorted(proposals, key=lambda p: -p[0]):
        if site.line in changed:
            continue
        candidate = lines.copy()
        candidate[site.line] = site.render(best)
        if clean("\n".join(candidate)):
            changed.add(site.line)
            imported += int(cross)
            lines = candidate
    return "\n".join(lines), dict(edits=len(changed), transfers=imported)


def train(rows, *, width=8):
    """Fit both branches from scratch, with no external checkpoint or prompt index."""
    from .compositional_trajectory import supported
    from .compositional_trajectory_transfer import mutual

    families = defaultdict(lambda: defaultdict(list))
    for question, source, label in rows:
        families[label][instructions(source)].append(question)
    cells, graphs, texts, targets = {}, [], [], []
    for label in sorted(families):
        table = supported(families[label])
        built = induce(table)
        if not built:
            continue
        graph, _, _ = built
        index = len(graphs)
        graphs.append(mutual(graph))
        cells.update(contrasts(index, table))
        for path, examples in sorted(table.items()):
            argc, usage = signature("\n".join(line for line, _ in path))
            texts.extend(examples)
            targets.extend([(index, argc - 1, usage)] * len(examples))
    if not graphs:
        raise ValueError("no supported statement graph")
    cls, argc, roles = zip(*targets, strict=True)
    y = torch.cat(
        [
            torch.nn.functional.one_hot(torch.tensor(cls), len(graphs)).float(),
            torch.nn.functional.one_hot(torch.tensor(argc), ARGS).float(),
            torch.tensor(roles, dtype=torch.float),
        ],
        dim=1,
    )
    router = learn_projection(texts, y)
    heads = fit_heads(cells, width)
    stats = dict(
        graphs=len(graphs),
        prompts=len(texts),
        aligned_sites=len(cells),
        shared_sites=len(heads["sites"]),
        shared_heads=len(heads["weights"]),
        alternatives=sum(len(w) for w in heads["weights"]),
        contrast_coefficients=sum(len(v) for w in heads["weights"] for v in w.values()),
    )
    return dict(graphs=graphs, router=router, heads=heads), stats


@torch.inference_mode()
def generate(model, texts):
    """Rank a base graph once. The two arms differ only in the expression mask."""
    graphs = model["graphs"]
    predictions = project(model["router"], texts)
    for text, prediction in zip(texts, predictions, strict=True):
        n = len(graphs)
        ranks, arities, roles = prediction[:n], prediction[n : n + ARGS], prediction[n + ARGS :]
        choices = []
        for i in ranks.argsort(descending=True).tolist()[:6]:
            graph = graphs[i]
            scores = project(graph["emission"], [text])[0].tolist()
            source, _ = decode(graph, scores)
            if not source or not clean(source):
                continue
            argc, usage = signature(source)
            penalty = (roles - torch.tensor(usage)).square().mean()
            score = ranks[i] + 0.1 * arities[argc - 1] - 0.25 * penalty
            choices.append((float(score), i, source))
        _, idx, source = max(choices, default=(0.0, -1, ""))
        row = {}
        for share, key in ((False, "local"), (True, "shared")):
            result, diag = revise(model["heads"], source, idx, text, share=share)
            row[key] = dict(
                question_sha256=fingerprint(text), answer=result, diag=dict(graph=idx, **diag)
            )
        yield row
