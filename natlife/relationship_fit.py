"""Train the relation reader and its neural reference binding, then score combined decisions."""

import json
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .expression import LIMIT, encode
from .joint_turn_data import lessons
from .reference_probes import SOCIAL_DEV, TASK_DEV
from .relationship import (
    EMPTY,
    NAME,
    PARENT,
    SCHEMA,
    SKIP,
    SURFACE,
    RelationNet,
    indicators,
    parts,
)
from .relationship_labels import histories, resolve
from .relationship_lessons import examples


def signature(text):
    return text.strip().rstrip("，。！呀啊?~？!～… ")


def dataset(seed, count, draw=examples):
    r = Random(seed)
    block = {signature(t) for t in SOCIAL_DEV + TASK_DEV}
    data = {}
    reject = set()
    for _ in range(count):
        for text, slots in draw(r):
            if not 0 < len(text) <= LIMIT or text in reject or signature(text) in block:
                continue
            if text in data and data[text] != slots:
                reject.add(text)
                del data[text]
            else:
                data[text] = slots
    for _ in range(max(100, count // 5)):
        for (t, _), v in lessons(r):
            if 0 < len(t) <= LIMIT and t not in reject and signature(t) not in block:
                data.setdefault(t, SKIP)
    # Hold every punctuation variant together.
    held = set(r.sample(sorted({signature(t) for t in data}), 4000))
    return (
        [(t, s) for t, s in data.items() if signature(t) not in held],
        [(t, s) for t, s in data.items() if signature(t) in held],
        dict(conflicting=len(reject), held_signatures=len(held), blocked=len(block)),
    )


def table(rows, surface=SURFACE):
    return encode([t for t, _ in rows]), parts([slots for _, slots in rows], surface)


def binder(inventory, schema=SCHEMA, examples=histories, binding=resolve):
    surface, focus, result = schema
    pairs = list(product(sorted(inventory), examples()))
    x = indicators(parts([a for a, b in pairs], surface), surface)
    y = indicators(parts([b for a, b in pairs], focus), focus)
    z = parts([binding(a, b) for a, b in pairs], result)
    return x, y, z


def loss(predictions, target):
    return sum(F.cross_entropy(x, y) for x, y in zip(predictions, target.T, strict=True))


@torch.no_grad()
def score(model, tensor, bind):
    x, h, y = tensor
    model.eval()
    logits = [model(a, b) for a, b in zip(x.split(192), h.split(192), strict=True)]
    scores = [torch.cat(z).softmax(1).max(1) for z in zip(*logits, strict=True)]
    confidence = torch.stack([t.values for t in scores], 1).amin(1)
    pred = torch.stack([t.indices for t in scores], 1)
    ok = pred.eq(y)
    settled = confidence >= 0.94
    expected = y[:, 4] != 0
    accepted = (pred[:, 4] != 0) & settled
    correct = ok[:, 4:].all(1)
    z = model.resolve(*bind[:2])
    perfect = torch.stack([p.argmax(1) for p in z], 1).eq(bind[2]).all(1)
    model.train()
    return dict(
        per_head=ok.sum(0).tolist(),
        n=len(x),
        exact=int(ok.all(1).sum()),
        positive=int(expected.sum()),
        used=int(accepted.sum()),
        valid=int((accepted & correct).sum()),
        false_positive=int((accepted & ~expected).sum()),
        binding=[int(perfect.sum()), len(perfect)],
    )


def run(
    seed=482906,
    steps=5650,
    *,
    name=NAME,
    parent=PARENT,
    draw=examples,
    count=5200,
    rate=0.00140,
    sources=(),
    resume=False,
    schema=SCHEMA,
    examples=histories,
    binding=resolve,
):
    surface, focus, result = schema
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    dst = ROOT / "adapters" / (name + ".pt")
    report = ROOT / "results" / ("train_" + name + ".json")
    if dst.exists() or report.exists():
        raise FileExistsError(dst)
    r = Random(seed)
    training, held, info = dataset(seed, count, draw)
    r.shuffle(training)
    training.sort(key=lambda row: len(row[0]))
    counts = Counter(t[0] for _, t in training)
    print(len(training), counts, flush=True)
    inventory = set(slots for _, slots in training)
    if not all(v in inventory for _, v in held):
        raise ValueError("Untrained combination")
    bind = binder(inventory, schema, examples, binding)
    x, y = table(training, surface)
    hx, hy = table(held, surface)
    options = examples()
    sample_prior = [EMPTY, ("agent", "agent", "warm"), ("agent", "user", "warm")]
    if len(focus) == 4:
        sample_prior = [(*v, "none" if v == EMPTY else "question") for v in sample_prior]
    contexts = [r.choice([*sample_prior, r.choice(options)]) for _ in held]
    z = parts([binding(v, c) for (s, v), c in zip(held, contexts, strict=True)], result)
    val = (hx, indicators(parts(contexts, focus), focus), torch.cat([hy, z], 1))
    model = (RelationNet.load(parent) if resume else RelationNet.warm(schema)).train()
    if model.schema != schema:
        raise ValueError("label schema")
    opt = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.007)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=rate * 0.05)
    start = monotonic()
    log = []
    for step in range(1, steps + 1):
        width = 1600
        lo = r.randint(0, len(x) - width)
        if r.random() < 0.06:
            lo = r.choice([0, len(x) - width])
        i = lo + torch.randint(width, (92,))
        q = x[i]
        q = q[:, : int(q.ne(0).sum(1).max())]
        u = torch.randint(len(bind[0]), (100,))
        l = loss(model.read(q), y[i]) + 0.9 * loss(model.resolve(bind[0][u], bind[1][u]), bind[2][u])
        opt.zero_grad(set_to_none=True)
        l.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step % 1000 == 0 or step == steps:
            record = dict(
                step=step,
                seconds=round(monotonic() - start, 3),
                loss=round(float(l.detach()), 5),
                **score(model, val, bind),
            )
            log.append(record)
            print(record, flush=True)
    with dst.open("xb") as f:
        torch.save(dict(schema=schema, model=model.state_dict()), f)
    ledger = sha256()
    for t, v in sorted(training):
        ledger.update(json.dumps([t, v], ensure_ascii=False).encode() + b"\n")
    info.update(
        seed=seed,
        steps=steps,
        params=sum(p.numel() for p in model.parameters()),
        training=len(x),
        counts=counts,
        rate=rate,
        history=log,
        ledger=ledger.hexdigest(),
        parent=digest(ROOT / "adapters" / (parent + ".pt")),
        sha256=digest(dst),
        source={
            f: digest(ROOT / f)
            for f in [
                Path(__file__).name,
                "relationship.py",
                "relationship_labels.py",
                "relationship_lessons.py",
                "joint_turn_data.py",
                "reference_probes.py",
                *sources,
            ]
        },
    )
    with report.open("x", encoding="utf8") as f:
        json.dump(info, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    run()
