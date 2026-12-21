"""Predict a procedure's interface and structure as a neural bottleneck before decoding."""

import ast
import re

import torch
from torch import nn
from torch.nn import functional as F

from .compositional_code import ContextualProgram
from .program_model import PAD, UNK

STRUCTURES = (
    ast.For,
    ast.While,
    ast.If,
    ast.IfExp,
    ast.ListComp,
    ast.DictComp,
    ast.Subscript,
    ast.Import,
    ast.ImportFrom,
    ast.Tuple,
    ast.Dict,
    ast.Set,
    ast.Compare,
    ast.Break,
    ast.Continue,
    ast.Slice,
    ast.Lambda,
    ast.BoolOp,
    ast.AugAssign,
    ast.Mod,
    ast.Pow,
    ast.Yield,
    ast.GeneratorExp,
    ast.Not,
    ast.List,
    ast.BitAnd,
    ast.Call,
    ast.Return,
)
MAX_ARGS = 8


def blueprint(source, words):
    # Only evaluated for teaching programs. No source parser is called during generation.
    tree = ast.parse(source)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "solve")
    args = [a.arg for a in fn.args.args]
    if not 1 <= len(args) <= MAX_ARGS:
        raise ValueError("unexpected number of arguments")
    names = {i for i, w in enumerate(words) if w.strip() in args}
    structure = [sum(isinstance(n, kind) for n in ast.walk(fn)) for kind in STRUCTURES]
    return (
        [len(args) - 1]
        + [int(i in names) for i in range(len(words))]
        + [int(n > 0) for n in structure]
        + [int(n > 1) for n in structure]
    )


def paraphrase(question, rng):
    # Discard an explicit signature in some phrasings. Keep the original argument list.
    return (
        re.sub(
            r"solve\s*\(([^()]+)\)",
            lambda m: rng.choice(("函数，参数依次为", "函数，输入为", "函数，依次传入 ")) + m[1],
            question,
        )
        if rng.random() < 0.45
        else question
    )


def separation(logits, truth):
    """Train sensitivity to the first behavior-changing token in a contrast pair."""
    n, t = truth.shape
    if n % 2 or logits.shape[:2] != truth.shape:
        raise ValueError("expected a batch of pairs")
    different = truth[::2] != truth[1::2]
    if not different.any(dim=1).all():
        raise ValueError("identical targets are not counterfactuals")
    positions = different.long().argmax(1).repeat_interleave(2)
    rows = torch.arange(n, device=truth.device)
    scores = logits[rows, positions]
    correct = truth[rows, positions]
    wrong = correct.view(-1, 2).flip(-1).reshape(-1)
    return F.softplus(1.0 + scores[rows, wrong] - scores[rows, correct]).mean()


class PlanningProgram(ContextualProgram):
    """N1 learns argument count, names and AST structure jointly with the program tokens."""

    def __init__(self, words, config, hidden):
        super().__init__(words, config, hidden)
        d = MAX_ARGS + len(words) + 2 * len(STRUCTURES)
        self.plan = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, d))
        self.revise = nn.Sequential(nn.Linear(d, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.mix = nn.Linear(hidden, hidden)
        self.final = nn.LayerNorm(hidden)
        nn.init.constant_(self.mix.bias, -1.4)

    def planning(self, ids, lengths):
        (z, k, v, mask), aux = super().encode(ids, lengths)
        sketch = self.plan(z)
        count = sketch[:, :MAX_ARGS].softmax(-1)
        props = sketch[:, MAX_ARGS:].sigmoid()
        bias = self.revise(torch.cat([count, props], -1))
        formed = self.final(z + self.mix(z).sigmoid() * bias)
        return (formed, k, v, mask), aux, sketch

    def encode(self, ids, lengths):
        m, a, _ = self.planning(ids, lengths)
        return m, a

    def loss(self, ids, lengths, outputs, supervision, *, paired=False, contrast=0.0):
        (z, *memory), aux, plan = self.planning(ids, lengths)
        head, labels, targets = supervision
        arity = F.cross_entropy(plan[:, :MAX_ARGS], targets[:, 0])
        props = plan[:, MAX_ARGS:]
        goals = targets[:, 1:].float()
        names = len(self.words)
        args = F.binary_cross_entropy_with_logits(
            props[:, :names], goals[:, :names], pos_weight=props.new_full((1,), 18.0)
        )
        nodes = F.binary_cross_entropy_with_logits(props[:, names:], goals[:, names:])
        prev = outputs[:, :-1]
        r = torch.rand_like(prev, dtype=torch.float)
        if paired:
            # Each adjacent pair shares exactly the same prefix perturbations.
            r = r[::2].repeat_interleave(2, 0)
        # Prefix noise includes incorrect, but real, vocabulary entries.
        noisy = prev.masked_fill((prev >= 4) & (r < 0.08), UNK)
        alternatives = torch.randint_like(prev, 4, names)
        if paired:
            alternatives = alternatives[::2].repeat_interleave(2, 0)
        noisy = torch.where((prev >= 4) & (r > 0.98), alternatives, noisy)
        logits, _ = self.write_tokens((F.dropout(z, 0.05, self.training), *memory), noisy)
        truth = outputs[:, 1:]
        present = torch.zeros_like(logits[:, 0]).scatter(1, truth, 1)
        lexical = F.binary_cross_entropy_with_logits(
            self.presence(z), present, pos_weight=z.new_full((1,), 3)
        )
        ce = F.cross_entropy(logits.transpose(1, 2), truth, ignore_index=PAD)
        alignment = F.cross_entropy(head(z), labels)
        diff = separation(logits, truth) if paired else 0.0
        with torch.no_grad():
            exact = ((logits.argmax(-1) == truth) | (truth == PAD)).all(1).sum()
        return (
            ce
            + contrast * diff
            + 0.06 * arity
            + 0.25 * args
            + 0.16 * nodes
            + 0.26 * lexical
            + 0.07 * alignment
            + 0.003 * aux,
            exact,
        )

    def checkpoint(self):
        return dict(super().checkpoint(), architecture="planning-v1")
