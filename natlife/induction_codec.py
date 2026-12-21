"""Micro-syntax and question scopes learned exclusively from the N1 training manifest.

Training examples have no persistent addresses. Each merged lexical unit must
be attested in multiple programs and must fit inside a short expression span.
"""

import ast
import re
import warnings
from collections import Counter
from dataclasses import dataclass

import torch

from .program_model import BOS, EOS, PAD, UNK, lex

ARGS = 8
MAX_PIECE = 6
MIN_PROGRAMS = 8
Q_MAX = 8192
ITEM_BITS = 12
RETURN_BITS = 8
DIM = ARGS * ITEM_BITS + RETURN_BITS
SIG = re.compile(r"[a-zA-Z_][a-zA-Z_0-9]*")
SCOPE = re.compile(r"[^。！？；\n]+[。！？；]?")
PUNCT = str.maketrans("，、；（）【】：≤≥−", " ,;()[]:≤≥-")


def function(source):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        try:
            tree = ast.parse(source)
        except (ValueError, SyntaxError, RecursionError, OverflowError):
            return None
    entries = [x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == "solve"]
    if len(entries) != 1:
        return None
    fn = entries[0]
    if fn.args.posonlyargs or not 1 <= len(fn.args.args) <= ARGS:
        return None
    return fn


def encode_arguments(source):
    """Give formal parameters stable addresses in the generated code stream.

    Replace only AST identifier positions, preserving strings and attributes.
    Nested lexical bindings with the same spelling are consistently renamed.
    """
    fn = function(source)
    if fn is None:
        return None
    args = [a.arg for a in fn.args.args]
    if len(set(args)) != len(args):
        return None
    rename = {name: f"_arg{i}" for i, name in enumerate(args)}
    if any(
        isinstance(n, ast.Name) and n.id in rename.values() and n.id not in args for n in ast.walk(fn)
    ):
        return None
    rows = source.encode("utf8").splitlines(True)
    replacements = {}
    for node in ast.walk(fn):
        if isinstance(node, ast.Name):
            word = node.id
        elif isinstance(node, ast.arg):
            word = node.arg
        else:
            continue
        if word in rename:
            replacements[node.lineno - 1, node.col_offset] = word
    for (i, offset), name in sorted(replacements.items(), reverse=True):
        old = name.encode("utf8")
        if rows[i][offset : offset + len(old)] != old:
            raise ValueError("invalid identifier extent")
        rows[i] = rows[i][:offset] + rename[name].encode("ascii") + rows[i][offset + len(old) :]
    return b"".join(rows).decode("utf8")


def signature(source):
    """Collect argument-use roles and return shapes. Pure syntactic supervision."""
    fn = function(source)
    if fn is None:
        return None
    args = {a.arg: i for i, a in enumerate(fn.args.args)}
    bits = [0] * DIM

    def mark(node, col):
        if isinstance(node, ast.Name) and node.id in args:
            bits[args[node.id] * ITEM_BITS + col] = 1

    def returned(val):
        k = 7
        if isinstance(val, (ast.List, ast.ListComp)):
            k = 0
        if isinstance(val, ast.Tuple):
            k = 1
        if isinstance(val, ast.Constant):
            k = 2 if type(val.value) == bool else 3 if type(val.value) in (int, float) else 4
        if isinstance(val, ast.Compare):
            k = 2
        if isinstance(val, ast.BinOp):
            k = 5
        if isinstance(val, ast.Call):
            k = 6
        bits[ARGS * ITEM_BITS + k] = 1

    for node in ast.walk(fn):
        if isinstance(node, ast.Name):
            mark(node, 0)
        elif isinstance(node, ast.Subscript):
            mark(node.value, 1)
            mark(node.slice, 2)
        elif isinstance(node, (ast.For, ast.comprehension)):
            mark(node.iter, 3)
            if isinstance(node.target, (ast.Tuple, ast.List)):
                mark(node.iter, 4)
        elif isinstance(node, ast.Attribute):
            mark(node.value, 5)
        elif isinstance(node, ast.Compare):
            for part in (node.left, *node.comparators):
                mark(part, 6)
        elif isinstance(node, ast.BinOp):
            mark(node.left, 7)
            mark(node.right, 7)
        elif isinstance(node, ast.Call):
            name = node.func.id if isinstance(node.func, ast.Name) else ""
            for arg in node.args:
                mark(
                    arg,
                    8
                    if name == "len"
                    else 9
                    if name == "range"
                    else 10
                    if name in ("sorted", "zip", "enumerate", "reversed", "set", "list", "sum")
                    else 11,
                )
        elif isinstance(node, ast.Return):
            returned(node.value)
    return len(args), bits


def scopes(text):
    # Overlapping windows remain small even inside a long sentence.
    chunks = []
    for seg in SCOPE.findall(text.lower().translate(PUNCT)):
        seq = "".join(seg.split())
        if not seq:
            continue
        for i in range(0, len(seq), 20):
            block = seq[max(0, i - 3) : i + 20]
            grams = [block[j : j + n] for n in (1, 2, 3, 4) for j in range(len(block) - n + 1)]
            grams.extend("id/" + name for name in SIG.findall(block))
            chunks.append(grams)
    return chunks or [[""]]


def make_lexicon(questions):
    counts = Counter()
    for q in questions:
        counts.update(sorted({w for row in scopes(q) for w in row}))
    return {key: i + 2 for i, (key, count) in enumerate(counts.most_common(Q_MAX)) if count >= 2}


def fuse(seq, learned):
    out = []
    i = 0
    while i < len(seq):
        if i + 1 < len(seq) and (seq[i], seq[i + 1]) in learned:
            out.append(seq[i] + seq[i + 1])
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out


def learn_units(sources, max_extra=700):
    rows = [lex(x) for x in sorted(set(sources))]
    atoms = sorted({word for row in rows for word in row})
    length = {w: 1 for w in atoms}
    passes = []
    while len(length) - len(atoms) < max_extra:
        pairs = Counter()
        for row in rows:
            pairs.update(
                sorted(
                    {
                        (a, b)
                        for a, b in zip(row, row[1:])
                        if "\n" not in a + b and length[a] + length[b] <= MAX_PIECE
                    }
                )
            )
        # One parallel pass cannot contain conflicting reductions.
        first, second = set(), set()
        current = []
        for (a, b), amount in pairs.most_common():
            if amount < MIN_PROGRAMS:
                break
            if a == b or a in second or b in first or a + b in length:
                continue
            first.add(a)
            second.add(b)
            current.append((a, b))
            length[a + b] = length[a] + length[b]
            if len(current) >= 28 or len(length) - len(atoms) >= max_extra:
                break
        if not current:
            break
        passes.append(current)
        active = set(current)
        rows = [fuse(row, active) for row in rows]
    return ["<pad>", "<start>", "<end>", "<unknown>", *length], passes


@dataclass
class Codec:
    words: list
    passes: list
    inputs: dict

    def __post_init__(self):
        self.index = {w: i for i, w in enumerate(self.words)}
        self.steps = [set(stage) for stage in self.passes]

    @classmethod
    def fit(cls, questions, sources):
        if not questions or not sources:
            raise ValueError("empty training set")
        return cls(*learn_units(sources), make_lexicon(questions))

    def question(self, text):
        return [[self.inputs.get(g, 1) for g in row] for row in scopes(text)]

    def program(self, canonical):
        row = lex(canonical)
        for stage in self.steps:
            row = fuse(row, stage)
        return [BOS, *[self.index.get(w, UNK) for w in row], EOS]

    def text(self, ids):
        return "".join(self.words[i] for i in ids if i > 3)

    def dump(self):
        return dict(words=self.words, passes=self.passes, inputs=self.inputs)


def pack(rows):
    size = max(len(x) for x in rows)
    flat = []
    offsets = []
    mask = []
    for row in rows:
        mask.append([True] * len(row) + [False] * (size - len(row)))
        for i in range(size):
            offsets.append(len(flat))
            if i < len(row):
                flat.extend(row[i])
    return torch.tensor(flat, dtype=torch.long), torch.tensor(offsets), torch.tensor(mask)


def pad(rows):
    n = max(len(x) for x in rows)
    return torch.tensor([list(x) + [PAD] * (n - len(x)) for x in rows])
