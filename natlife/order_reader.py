"""Multi-head policy over independently decoded operations for ordered data.

The only input to the reader is a question. Fixed type constraints exclude
nonsensical combinations. No question, example, program or AST is stored in
the fitted weights. Fallback decisions are learned from out-of-domain text.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from random import Random

import torch
from torch import nn
from torch.nn.functional import cross_entropy

from .order_course import language

SLOTS = ("support", "view", "measure", "where", "reduce", "empty", "mod", "arity")
SEED = 390731
CAP = 14000
HIDDEN = 72


def surface(question):
    q = re.sub(r"[\s]+", "", unicodedata.normalize("NFKC", question).lower())
    return q.replace("≤", "<=").replace("≥", ">=").replace("×", "*").replace("−", "-")


def grams(question):
    raw = surface(question)
    # Preserve the order of the two indexed operands under identifier changes.
    base = re.sub(r"[a-z_][a-z_0-9]*\[([a-z])\]", r"[\1]", raw)
    base = re.sub(r"(?<!\[)[a-z_][a-z_0-9]*", "@", base)
    for mode, text in (("", raw), (":", base)):
        for n in range(1 if not mode else 2, 6):
            for i in range(len(text) + 1 - n):
                yield mode + text[i : i + n]


def inventory():
    domain = tuple(language())
    labels = [tuple((0, 1))]
    vectors = [(*p.tokens(), p.arity) for p in domain]
    labels.extend(tuple(sorted(set(v))) for v in zip(*vectors, strict=True))
    indices = [
        [symbols.index(token) for token, symbols in zip(row, labels[1:], strict=True)] for row in vectors
    ]
    return domain, tuple(labels), torch.tensor(indices, dtype=torch.long)


def features(rows, vocab):
    return [sorted({vocab[g] for g in grams(q) if g in vocab}) or [0] for q in rows]


def pack(batch):
    offsets = [0]
    ids = []
    for a in batch:
        ids.extend(a)
        offsets.append(len(ids))
    return (
        torch.tensor(ids),
        torch.tensor(offsets[:-1]),
        torch.tensor([math.sqrt(len(a)) for a in batch]),
    )


class Reader(nn.Module):
    def __init__(self, size, classes):
        super().__init__()
        self.widths = [len(c) for c in classes]
        cols = sum(self.widths)
        self.marks = nn.EmbeddingBag(size, cols + HIDDEN, mode="sum")
        self.hidden = nn.Sequential(
            nn.LayerNorm(HIDDEN), nn.Linear(HIDDEN, 96), nn.GELU(), nn.Linear(96, cols)
        )
        nn.init.normal_(self.marks.weight, std=0.023)

    def forward(self, ids, offsets, norm):
        z = self.marks(ids, offsets) / norm.unsqueeze(1)
        out = z[:, :-HIDDEN] + self.hidden(z[:, -HIDDEN:])
        return out.split(self.widths, dim=1)


def dataset(train, negatives, labels, snippets=()):
    examples = [q for q, _ in train] + negatives + [q for q, _ in snippets]
    vocab = Counter()
    for text in examples:
        vocab.update(set(grams(text)))
    # Ties are sorted lexically for repeatable fingerprints across processes.
    vocabulary = {
        term: i + 1 for i, term in enumerate(sorted(vocab, key=lambda x: (-vocab[x], x))[:CAP])
    }
    xs = features(examples, vocabulary)
    targets = []
    for _, p in train:
        label = (1, *p.tokens(), p.arity)
        targets.append([options.index(x) for x, options in zip(label, labels, strict=True)])
    targets.extend([[0] + [-100] * (len(SLOTS) - 1) for _ in negatives])
    for _, partial in snippets:
        targets.append(
            [
                options.index(partial[k]) if k in partial else -100
                for k, options in zip(SLOTS, labels, strict=True)
            ]
        )
    return vocabulary, xs, torch.tensor(targets, dtype=torch.long)


def learn(rows, rejects, epochs=12, snippets=()):
    if not rows or not rejects:
        raise ValueError("need fitted positive and negative examples")
    torch.manual_seed(SEED)
    rng = Random(SEED)
    _, labels, _ = inventory()
    vocab, xs, ys = dataset(rows, rejects, labels, snippets)
    net = Reader(len(vocab) + 1, labels)
    opt = torch.optim.AdamW(net.parameters(), lr=0.014, weight_decay=0.003, foreach=False)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0018)
    log = []
    for epoch in range(epochs):
        loss_sum = count = 0
        net.train()
        order = list(range(len(xs)))
        rng.shuffle(order)
        for start in range(0, len(order), 168):
            indices = order[start : start + 168]
            chunk = []
            for i in indices:
                row = xs[i]
                rate = rng.choice((0, 0.05, 0.09, 0.15, 0.22))
                chunk.append([z for z in row if rng.random() > rate] or row)
            pred = net(*pack(chunk))
            target = ys[indices].t()
            losses = [
                cross_entropy(logits, y, reduction="sum") / (y != -100).sum().clamp(min=1)
                for logits, y in zip(pred, target, strict=True)
            ]
            loss = sum(losses)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            loss_sum += float(loss.detach()) * len(indices)
            count += len(indices)
        decay.step()
        log.append(round(loss_sum / count, 6))
        print("reader", epoch + 1, log[-1], flush=True)
    model = {"vocabulary": vocab, "state": net.state_dict(), "labels": labels}
    return model, {
        "epochs": epochs,
        "seed": SEED,
        "vocabulary": len(vocab),
        "parameters": sum(p.numel() for p in net.parameters()),
        "loss": log,
    }


class Decoder:
    def __init__(self, saved):
        self.domain, labels, self.lut = inventory()
        if labels != saved["labels"]:
            raise ValueError("changed operation vocabulary")
        self.vocab = saved["vocabulary"]
        self.net = Reader(1 + len(self.vocab), labels)
        self.net.load_state_dict(saved["state"])
        self.net.eval()

    @torch.inference_mode()
    def read(self, questions):
        for i in range(0, len(questions), 80):
            xs = features(questions[i : i + 80], self.vocab)
            raw = self.net(*pack(xs))
            support = raw[0].softmax(1)[:, 1]
            # No nearest-program index. Every well-typed expression, including
            # those absent from the course, has a score under the same heads.
            total = 0
            for k, head in enumerate(raw[1:]):
                term = head.log_softmax(1).index_select(1, self.lut[:, k])
                total = total + (0.56 if k == 6 else 1.0) * term
            prob, idx = total.softmax(1).max(1)
            for j, k in enumerate(idx.tolist()):
                yield self.domain[k], float(support[j]), float(prob[j])
