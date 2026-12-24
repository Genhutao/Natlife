"""Transfer a learned numerical update from sequences to generated programs.

The writer has no source programs at inference. It chooses a site from AST
use relationships and emits normalized expression tokens, copying only the two
operand names of the selected assignment. Tuple additions are candidates too.
"""

import ast
import io
import re
import tokenize

import torch
from torch import nn

from .program_general import Generator
from .program_semantic import Reader, encode

SLOTS = ("operand_a", "operand_b")
USE = (
    ast.Compare,
    ast.UnaryOp,
    ast.BinOp,
    ast.Subscript,
    ast.Tuple,
    ast.List,
    ast.Call,
    ast.Return,
    ast.IfExp,
    ast.BoolOp,
    ast.Assign,
    ast.If,
    ast.For,
)


def candidates(tree):
    # Deliberately omit variable names, source positions and graph identifiers.
    parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    for node in ast.walk(tree):
        if (
            not isinstance(node, ast.Assign)
            or len(node.targets) != 1
            or not isinstance(node.targets[0], ast.Name)
        ):
            continue
        val = node.value
        if not isinstance(val, ast.BinOp) or not isinstance(val.op, ast.Add):
            continue
        if not isinstance(val.left, ast.Name) or not isinstance(val.right, ast.Name):
            continue
        uses = [
            u
            for u in ast.walk(tree)
            if isinstance(u, ast.Name)
            and isinstance(u.ctx, ast.Load)
            and u.id == node.targets[0].id
        ]
        context = [parents[u] for u in uses]
        observed = [any(isinstance(u, cls) for u in context) for cls in USE]
        # Distinguish a key from the datum associated with it.
        observed.extend(
            [
                any(
                    isinstance(p, ast.Subscript) and p.slice is u
                    for u, p in zip(uses, context, strict=True)
                ),
                any(
                    isinstance(p, ast.Assign)
                    and p.value is u
                    and any(isinstance(t, ast.Subscript) for t in p.targets)
                    for u, p in zip(uses, context, strict=True)
                ),
            ]
        )
        yield node, [float(x) for x in observed]


def normalized(form, names):
    tokens = tokenize.generate_tokens(io.StringIO(ast.unparse(form)).readline)
    return [names.get(t.string, t.string) for t in tokens if t.string]


class Edit(nn.Module):
    def __init__(self, nfeatures, styles, width, vocab):
        super().__init__()
        self.site = nn.Linear(nfeatures, 1, bias=False)
        self.emit = nn.Embedding(styles, width * vocab)
        self.width = width
        self.vocab = vocab
        nn.init.zeros_(self.site.weight)
        nn.init.zeros_(self.emit.weight)

    def forward(self, x, styles):
        return self.site(x).flatten(), self.emit(styles).reshape(-1, self.width, self.vocab)


class Composer:
    def __init__(self, data, base):
        self.base = Generator(base)
        self.edits = Edit(*data["dims"])
        self.edits.load_state_dict(data["edits"])
        self.edits.eval()
        self.lexicon = data["lexicon"]
        self.features = data["terms"]
        self.reader = Reader(1 + len(self.features), data["widths"])
        self.reader.load_state_dict(data["reader"])
        self.reader.eval()

    @torch.inference_mode()
    def interpret(self, text):
        clauses = [v for v in re.split(r"[。；！？;\n]+", text) if v.strip()] or [""]
        inputs = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(encode(c, self.features)) for c in clauses], batch_first=True
        )
        heads = self.reader(inputs)
        labels = []
        evidence = []
        for logits in heads:
            # Each clause competes with an explicit "irrelevant" logit.
            odds = logits[:, :-1] - logits[:, -1:]
            best, sources = odds.max(0)
            i = int(best.argmax())
            evidence.append(int(sources[i]))
            labels.append(i)
        return labels, evidence

    @torch.inference_mode()
    def compose(self, source, mode, without_site=False):
        if not source:
            return "", -1
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return "", -1
        pool = list(candidates(tree))
        if not pool:
            return "", -1
        x = torch.tensor([r for _, r in pool])
        where, out = self.edits(x, torch.tensor([mode]))
        chosen = int(where.argmax()) if not without_site else 0
        loc = pool[chosen][0].value
        names = dict(zip(SLOTS, (loc.left.id, loc.right.id), strict=True))
        tokens = [self.lexicon[i] for i in out[0].argmax(-1)]
        if "<end>" not in tokens or loc.lineno != loc.end_lineno:
            return "", chosen
        parts = [names.get(t, t) for t in tokens[: tokens.index("<end>")]]
        lines = source.splitlines(keepends=True)
        line = lines[loc.lineno - 1].encode()
        lines[loc.lineno - 1] = (
            line[: loc.col_offset] + " ".join(parts).encode() + line[loc.end_col_offset :]
        ).decode()
        return "".join(lines), chosen

    @torch.inference_mode()
    def generate(self, text, branch="full"):
        labels, sources = self.interpret(text)
        if branch == "pooled":
            _, old = self.base.generate(text)
            labels[:5] = old
        source = self.base.decode(labels[:5])
        if branch == "additive":
            return source, labels, sources, -1
        if branch not in ("full", "pooled", "first"):
            raise ValueError("unknown branch")
        program, site = self.compose(source, labels[-1], branch == "first")
        return program, labels, sources, site
