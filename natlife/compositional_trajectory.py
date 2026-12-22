"""Learn a control-flow path from co-occurring instructions in verified programs.

A graph is induced from a family of training programs, rather than from a fixed
problem template. A vertex is one statement line and reverse occurrence count.
Edges are locally observed transitions, not a trie of complete programs. The
decoder can traverse combinations of branches that were never observed together.
A separate agreement filter learns distant, pairwise dependencies between
instructions. Neither prompts nor training paths are stored by the model.
"""

import ast
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations

import torch

from .construct_projection import matrix, normalize, phrases, scale, vocabulary
from .construct_structure import code_shape
from .induction_codec import encode_arguments
from .induction_sections import canonical_intent


def instructions(source):
    """Distinguish repeated statements, keeping shared tails aligned."""
    body = encode_arguments(source)
    if not body:
        raise ValueError("missing function")
    seq = []
    seen = Counter()
    for line in reversed(ast.unparse(ast.parse(body)).splitlines()):
        if line.strip():
            seen[line] += 1
            seq.append((line, seen[line]))
    return tuple(reversed(seq))


def supported(table, minimum=2):
    """No program-specific output symbols or single-demonstration paths."""
    if minimum < 2:
        raise ValueError("need multiple witnesses per instruction")
    while table:
        counts = Counter(x for path in table for x in path)
        keep = {k: v for k, v in table.items() if all(counts[x] >= minimum for x in k)}
        if len(keep) == len(table):
            return keep
        table = keep
    return {}


def learn_projection(samples, targets, capacity=2048, ridge=0.05):
    rows = [phrases(canonical_intent(text)) for text in samples]
    vocab = vocabulary(rows, capacity)
    x = matrix(rows, vocab)
    weight = scale(x)
    x = normalize(x, weight)
    if x.size(0) <= x.size(1):
        gram = x @ x.T
        gram.diagonal().add_(ridge)
        learned = x.T @ torch.cholesky_solve(targets, torch.linalg.cholesky(gram))
    else:
        gram = x.T @ x
        gram.diagonal().add_(ridge)
        learned = torch.cholesky_solve(x.T @ targets, torch.linalg.cholesky(gram))
    if not torch.isfinite(learned).all():
        raise ValueError("nonfinite model")
    return dict(vocab=vocab, weight=weight, coeff=learned)


def project(model, texts):
    x = matrix([phrases(canonical_intent(text)) for text in texts], model["vocab"])
    return normalize(x, model["weight"]) @ model["coeff"]


def induce(table):
    """Factor paths into a transition graph and nonlocal instruction constraints."""
    table = supported(table)
    if len(table) < 4:
        return
    index = {}
    following = defaultdict(set)
    present = []
    prompts = []
    keys = []
    for count, (path, questions) in enumerate(sorted(table.items())):
        sequence = [index.setdefault(key, len(index)) for key in path]
        for a, b in zip([-1, *sequence], [*sequence, -1], strict=True):
            following[a].add(b)
        present.append(set(sequence))
        keys.extend([count] * len(questions))
        prompts.extend(questions)
    patterns = [{i for i, row in enumerate(present) if j in row} for j in range(len(index))]
    # Families with a single variable choice would just retrieve whole examples.
    distinct = {frozenset(p) for p in patterns if len(p) < len(present)}
    if len(distinct) < 3 or all(not a & b for a, b in combinations(distinct, 2)):
        return
    required = [sum(1 << i for i, other in enumerate(patterns) if pat <= other) for pat in patterns]
    excluded = [sum(1 << i for i, other in enumerate(patterns) if not pat & other) for pat in patterns]
    outcomes = torch.tensor(
        [[i in row for i in range(len(index))] for row in present], dtype=torch.float
    )
    graph = dict(
        names=[x for x, _ in index],
        edges={i: sorted(choices) for i, choices in following.items()},
        required=required,
        excluded=excluded,
        bound=max(map(len, present)),
        emission=learn_projection(prompts, outcomes[keys]),
    )
    return graph, prompts, len(table)


def decode(graph, prediction, *, agreement=True, width=24):
    # Score a complete path by its predicted binary instruction membership.
    # The common empty-set loss cancels. No generated program is executed here.
    weights = [2.0 * raw - 1.0 for raw in prediction]
    paths = [(0.0, -1, (), 0, 0, 0)]
    completed = []
    for _ in range(graph["bound"] + 1):
        pending = []
        for score, node, steps, chosen, needs, blocked in paths:
            for next_id in graph["edges"][node]:
                if next_id == -1:
                    if not (needs & ~chosen):
                        completed.append((score, steps))
                    continue
                bit = 1 << next_id
                if bit & (blocked | chosen):
                    continue
                must = needs | graph["required"][next_id] if agreement else 0
                avoid = blocked | graph["excluded"][next_id] if agreement else 0
                if must & avoid:
                    continue
                pending.append(
                    (score + weights[next_id], next_id, (*steps, next_id), chosen | bit, must, avoid)
                )
        paths = sorted(pending, reverse=True)[:width]
        if not paths:
            break
    for score, sequence in sorted(completed, reverse=True):
        answer = "\n".join(graph["names"][i] for i in sequence)
        if code_shape(answer).valid:
            return answer, score
    return "", float("-inf")


@dataclass
class Trajectory:
    router: dict
    graphs: list

    def generate(self, texts, *, agreement=True):
        ranks = project(self.router, texts).argsort(dim=1, descending=True)
        for row, text in zip(ranks.tolist(), texts, strict=True):
            for index in row[:4]:
                graph = self.graphs[index]
                prediction = project(graph["emission"], [text])[0]
                answer, _ = decode(graph, prediction.tolist(), agreement=agreement)
                if answer:
                    yield answer, index
                    break
            else:
                yield "", -1


def train(rows):
    families = defaultdict(lambda: defaultdict(list))
    for prompt, program, tag in rows:
        families[tag][instructions(program)].append(prompt)
    graphs, prompts, labels, programs = [], [], [], 0
    for tag in sorted(families):
        result = induce(families[tag])
        if not result:
            continue
        graph, examples, n = result
        labels.extend([len(graphs)] * len(examples))
        prompts.extend(examples)
        graphs.append(graph)
        programs += n
    if not graphs:
        raise ValueError("no reusable graphs in training")
    target = torch.nn.functional.one_hot(torch.tensor(labels), len(graphs)).float()
    router = learn_projection(prompts, target)
    meta = dict(
        paths=programs,
        prompts=len(prompts),
        graphs=len(graphs),
        instructions=sum(len(g["names"]) for g in graphs),
        coefficients=router["coeff"].numel() + sum(g["emission"]["coeff"].numel() for g in graphs),
    )
    return Trajectory(router, graphs), meta
