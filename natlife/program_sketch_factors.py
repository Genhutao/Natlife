"""Discover lexical decisions shared between languages from aligned training pairs."""

from collections import defaultdict
from itertools import combinations
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .neural_dialogue import restore
from .program_model import BOS, EOS, lex, vocabulary
from .program_sketch import (
    CODE,
    FORMAT,
    PARENT,
    Edit,
    Intent,
    Programmer,
    Writer,
    vector,
)
from .program_sketch import NAME as FIRST
from .program_sketch_course import lines
from .program_sketch_fit import HOLD, ROOT, config, digest, signature, write_report

SLOT = "¶"
NAME = FIRST + "_factors"


def discover(data):
    """Two observed training programs differing in only one lexical node
    give a minimal pair. Pool consistent changes across language boundaries."""
    observations = defaultdict(list)
    for (fa, a), (fb, b) in combinations(data, 2):
        if fa[0] != fb[0] or fa[2] != fb[2] or fa[1] == fb[1]:
            continue
        x, y = lex(a), lex(b)
        if len(x) != len(y):
            continue
        edits = [i for i, (u, v) in enumerate(zip(x, y, strict=True)) if u != v]
        if len(edits) == 1:
            j = edits[0]
            observations[fa].append((j, x[j]))
            observations[fb].append((j, y[j]))
    aligned = {}
    for facts, rows in observations.items():
        if len(set(rows)) != 1:
            continue
        j, value = rows[0]
        aligned[facts] = (j, value)
    shared = {}
    for key, (i, v) in aligned.items():
        if any(k[0] != key[0] and k[1] == key[1] and x == v for k, (_, x) in aligned.items()):
            shared[key] = (i, v)
    # Once two languages agree, locate the same node in a third language
    # with a single demonstration for this decision. Reject ambiguous copies.
    for key, src in data:
        unique = {op for k, (_, op) in shared.items() if k[1] == key[1]}
        if len(unique) == 1 and key not in shared:
            (op,) = unique
            seq = lex(src)
            if seq.count(op) == 1:
                shared[key] = (seq.index(op), op)
    return shared


class Factored(Writer):
    def __init__(self, vocab):
        super().__init__(vocab)
        # The shared node is not conditioned on the target language.
        self.register_buffer("equivalent", torch.eye(sum(map(len, CODE))))
        self.choice = nn.Sequential(nn.Linear(len(CODE[1]), 36), nn.SiLU(), nn.Linear(36, len(vocab)))

    def forward(self, factors, x, h=None):
        return super().forward(factors @ self.equivalent, x, h)

    @torch.inference_mode()
    def generate(self, programs):
        drafts = super().generate(programs)
        emitted = self.choice(vector([(p[1],) for p in programs], (CODE[1],))).argmax(1).tolist()
        return [
            s.replace(SLOT, self.vocab[i]) if s and self.vocab[i] != SLOT else None
            for s, i in zip(drafts, emitted, strict=True)
        ]


def load(name=NAME):
    ck = restore(name)
    if ck["format"] != FORMAT or ck["projection"] != PARENT:
        raise ValueError("program schema")
    views = (Intent(), Edit(), Factored(ck["vocab"]))
    for m, k in zip(views, ("reader", "edit", "writer"), strict=True):
        m.load_state_dict(ck[k])
        m.eval()
    return Programmer(*views)


def fit(seed, steps):
    torch.manual_seed(seed)
    train = [(f, t) for f, t in lines() if f not in HOLD]
    common = discover(train)
    labels = {}
    train_y = []
    for f, t in train:
        seq = lex(t)
        if f in common:
            j, op = common[f]
            if labels.setdefault(f[1], op) != op:
                raise ValueError("ambiguous shared node")
            seq[j] = SLOT
        train_y.append(seq)
    vocab = vocabulary([t for _, t in train]) + [SLOT]
    assert len(set(vocab)) == len(vocab)
    ids = [[BOS] + [vocab.index(t) for t in seq] + [EOS] for seq in train_y]
    width = max(len(v) for v in ids)
    batch = torch.tensor([v + [0] * (width - len(v)) for v in ids])
    x, y = batch[:, :-1], batch[:, 1:]
    idx = vector([(k,) for k in labels], (CODE[1],))
    targets = torch.tensor([vocab.index(k) for k in labels.values()])
    enc = vector([key for key, t in train], CODE)
    net = Factored(vocab)
    # Tie the representations of task variants only when training has a
    # common sequence after removing the single changed operation.
    equivalence = defaultdict(set)
    for (f, t), seq in zip(train, train_y, strict=True):
        if f in common:
            equivalence[tuple(seq)].add(len(CODE[0]) + CODE[1].index(f[1]))
    for group in sorted(equivalence.values(), key=len):
        indices = sorted(group)
        for i in indices:
            net.equivalent[i, indices] = 1.0 / len(indices)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.002)
    for step in range(1, steps + 1):
        z, _ = net(enc, x)
        slots = net.choice(idx)
        loss = F.cross_entropy(z.transpose(1, 2), y, ignore_index=0) + 0.3 * F.cross_entropy(
            slots, targets
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        if (
            step % 25 == 0
            and float(loss.detach()) < 0.0018
            and z.argmax(-1).masked_fill(y.eq(0), 0).eq(y).all()
        ):
            break
    net.eval()
    assert net.generate([f for f, t in train]) == [t for f, t in train]
    info = dict(
        used=len(train),
        inputs=signature(train),
        held=HOLD,
        steps=step,
        locations=len(common),
        labels=len(labels),
        params=sum(t.numel() for t in net.parameters()),
    )
    return net, info


def compare(net):
    prompts = list(lines())
    vs = net.generate([f for f, t in prompts])
    return [
        {"concept": f, "exact": t == v, "submission": v}
        for (f, t), v in zip(prompts, vs, strict=True)
        if f in HOLD
    ]


def run(seed=2612, steps=650, *, trial=False):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    dest = ROOT / "adapters" / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if not trial and (dest.exists() or report.exists()):
        raise FileExistsError(NAME)
    writer, stats = fit(seed, steps)
    print(stats, flush=True)
    if trial:
        print(compare(writer))
        return
    cfg = config(FIRST)
    if cfg["writer"]["training_hash"] != stats["inputs"]:
        raise ValueError("writer input drift")
    base = torch.load(ROOT / "adapters" / (FIRST + ".pt"), weights_only=True, map_location="cpu")
    with dest.open("xb") as stream:
        torch.save({**base, "writer": writer.state_dict(), "vocab": writer.vocab}, stream)
    results = compare(writer)
    baseline = compare(Programmer.load(FIRST).writer)
    print("earlier / factored", [r["exact"] for r in baseline], [r["exact"] for r in results])
    write_report(
        report,
        dict(
            seed=seed,
            steps=steps,
            training=stats,
            sha256=digest(dest),
            parent=cfg["sha256"],
            sources={**cfg["sources"], Path(__file__).name: digest(Path(__file__))},
            previous=baseline,
            predictions=results,
            scope="Lexical equality only. Three intentionally excluded combinations in a small shared family, tested after training. No independent hard coding credit.",
        ),
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--trial", action="store_true")
    run(**vars(p.parse_args()))
