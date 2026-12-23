"""Trainable character spans and factor supervision for reading an order task.

Only composite and partial operation labels supervise the text encoder. The
scorer traverses the same type inventory for every question. It has no access
to answers, submitted code, a compiler, or any previous questions.
"""

from __future__ import annotations

import re
from random import Random

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .order_program import AFFINE, BOUNDS
from .order_reader import SLOTS, inventory, surface

SEED = 626347
AUX = ("first", "second", "lo_edge", "hi_edge")
IDENT = r"[a-z_][a-z_0-9]*"
INDEXED = re.compile(rf"{IDENT}\[({IDENT})\]")
VARIABLE = re.compile(IDENT)


def canonical(question):
    """Collapse identifier spellings but preserve distinct indexed operands.

    Sorting index names is only a convention for allocating symbols. A renamed
    index need not have the same order, so it is not a semantic binding oracle.
    """
    text = surface(question)
    indices = {s: chr(0xE000 + i) for i, s in enumerate(sorted(set(INDEXED.findall(text))))}
    return VARIABLE.sub(
        lambda m: indices.get(m[0], m[0] if m[0] in ("abs", "min", "max", "sum", "mod") else "@"),
        text,
    )


def factors(attrs):
    """Factor a supervised relation into signed weights and endpoint tests."""
    result = dict(attrs)
    if "measure" in attrs:
        result["first"], result["second"] = AFFINE.get(attrs["measure"], (0, 0))
    if "where" in attrs:
        low, high = BOUNDS.get(attrs["where"], (None, None))
        # Separate open, closed and absent bounds for both one- and two-sided predicates.
        result["lo_edge"] = 0 if low is None else (-1 if low in ("1", "b + 1") else 1)
        result["hi_edge"] = 0 if high is None else (-1 if high in ("-1", "b - 1", "c - 1") else 1)
    return result


def targets(plan):
    return factors(dict(zip(SLOTS, (1, *plan.tokens(), plan.arity), strict=True)))


def inventory_with_factors():
    domain, labels, lut = inventory()
    attrs = [targets(plan) for plan in domain]
    extra = [tuple(sorted({row[k] for row in attrs})) for k in AUX]
    matrix = [[options.index(row[k]) for k, options in zip(AUX, extra, strict=True)] for row in attrs]
    return domain, (*labels, *extra), torch.cat((lut, torch.tensor(matrix)), 1)


def encode(attrs, labels):
    return [
        options.index(attrs[name]) if name in attrs else -100
        for name, options in zip((*SLOTS, *AUX), labels, strict=True)
    ]


def vector(text, vocab):
    return torch.tensor([vocab.get(c, 1) for c in text] or [1], dtype=torch.int)


def training_data(rows, negatives, snippets, labels):
    texts = []
    ys = []
    for question, p in rows:
        texts.append(canonical(question))
        ys.append(encode(targets(p), labels))
    for question in negatives:
        texts.append(canonical(question))
        ys.append(encode({"support": 0}, labels))
    for question, partial in snippets:
        texts.append(canonical(question))
        ys.append(encode(factors(partial), labels))
    vocab = {c: i + 2 for i, c in enumerate(sorted(set("".join(texts))))}
    return vocab, [vector(t, vocab) for t in texts], torch.tensor(ys)


def spans(x, width, step):
    """Contiguous channels-last implementation of dilated 1D convolution input."""
    length = x.shape[1]
    pad = step * (width // 2)
    buffer = F.pad(x, (0, 0, pad, pad))
    return torch.cat([buffer[:, i : i + length] for i in range(0, width * step, step)], dim=2)


class ConceptReader(nn.Module):
    def __init__(self, size, labels):
        super().__init__()
        self.widths = tuple(map(len, labels))
        self.letters = nn.Embedding(size, 16, padding_idx=0)
        self.local = nn.Linear(5 * 16, 64)
        self.phrase = nn.Linear(3 * 64, 80)
        self.heads = nn.Sequential(
            nn.LayerNorm(144),
            nn.Linear(144, 192),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(192, sum(self.widths)),
        )

    def forward(self, ids):
        pad = ids.eq(0).unsqueeze(2)
        x = self.letters(ids)
        local = self.local(spans(x, 5, 1))
        # Exclude activations beyond the end, including biases. Otherwise a
        # short question gives different results depending on batch neighbors.
        h = F.gelu(local).masked_fill(pad, 0)
        phrase = self.phrase(spans(h, 3, 4))
        pooled = torch.cat([z.masked_fill(pad, -torch.inf).amax(1) for z in (local, phrase)], dim=1)
        return self.heads(pooled).split(self.widths, dim=1)


def chunks(xs, rng, size):
    # Reshuffle locally after bucketing. This avoids padding every question
    # to the length of a long outlier while varying the batch each epoch.
    order = list(range(len(xs)))
    rng.shuffle(order)
    order.sort(key=lambda i: len(xs[i]))
    batches = []
    for start in range(0, len(xs), size * 16):
        block = order[start : start + size * 16]
        rng.shuffle(block)
        batches.extend(block[j : j + size] for j in range(0, len(block), size))
    rng.shuffle(batches)
    return batches


def learn(rows, negatives, snippets=(), epochs=12):
    if not rows or not negatives or epochs <= 0:
        raise ValueError("need both support labels and a positive epoch count")
    torch.manual_seed(SEED)
    rng = Random(SEED)
    _, labels, _ = inventory_with_factors()
    vocab, xs, ys = training_data(rows, negatives, snippets, labels)
    model = ConceptReader(len(vocab) + 2, labels)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.004, foreach=False)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00035)
    log = []
    for epoch in range(epochs):
        seen = total = 0
        for indices in chunks(xs, rng, 128):
            ids = pad_sequence([xs[i] for i in indices], batch_first=True)
            # The OOV embedding is trained even if all characters were in the course.
            rate = rng.choice((0.0, 0.01, 0.02, 0.04))
            if rate:
                ids.masked_fill_((torch.rand(ids.shape) < rate) & ids.ne(0), 1)
            logits = model(ids)
            target = ys[indices].t()
            loss = 0
            for k, (raw, label) in enumerate(zip(logits, target, strict=True)):
                # Rejects carry only a support target. Clues supervise only
                # their known fields and the corresponding projections.
                err = F.cross_entropy(raw, label, reduction="sum")
                weight = 0.32 if k >= len(SLOTS) else 1.0
                loss = loss + weight * err / (label != -100).sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            total += float(loss.detach()) * len(indices)
            seen += len(indices)
        decay.step()
        log.append(round(total / seen, 6))
        print("concepts", epoch + 1, log[-1], flush=True)
    return dict(vocabulary=vocab, state=model.state_dict(), labels=labels), dict(
        epochs=epochs, seed=SEED, vocabulary=len(vocab),
        parameters=sum(p.numel() for p in model.parameters()), loss=log,
    )


class Decoder:
    def __init__(self, saved):
        self.domain, labels, self.lut = inventory_with_factors()
        if labels != saved["labels"]:
            raise ValueError("changed operation vocabulary")
        self.vocab = saved["vocabulary"]
        self.model = ConceptReader(len(self.vocab) + 2, labels)
        self.model.load_state_dict(saved["state"])
        self.model.eval()

    @torch.inference_mode()
    def read(self, questions):
        for start in range(0, len(questions), 80):
            xs = [vector(canonical(q), self.vocab) for q in questions[start : start + 80]]
            raw = self.model(pad_sequence(xs, batch_first=True))
            support = raw[0].softmax(1)[:, 1]
            total = 0
            for k, head in enumerate(raw[1:]):
                term = head.log_softmax(1).index_select(1, self.lut[:, k])
                weight = 0.16 if k >= len(SLOTS) - 1 else (0.56 if k == 6 else 1.0)
                total = total + weight * term
            prob, idx = total.softmax(1).max(1)
            for j, k in enumerate(idx.tolist()):
                yield self.domain[k], float(support[j]), float(prob[j])
