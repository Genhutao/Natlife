"""Fit two factors of a historical query. Use former dialogue courses as interference."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .joint_turn_data import lessons
from .moment import LIMIT, NAME, PARENT, SCHEMA, Moment, inputs
from .moment_course import BLOCK, PASS, draw, norm
from .moment_probes import DEV
from .relationship_affect_fit import course
from .response_attitude_fit import sample
from .role_entry_intent import examples as cast


def dataset(seed, count, gen=draw):
    r = Random(seed)
    banned = set(BLOCK)
    table = {}

    def add(t, fields):
        v = norm(t)
        if not v or len(t) > LIMIT or v in banned:
            return
        if t in table and table[t] != fields:
            banned.add(v)
        else:
            table[t] = fields

    for _ in range(count):
        for t, fields in gen(r):
            add(t, fields)
    for _ in range(count // 5):
        for (t, phase), _ in lessons(r):
            add(t, PASS)
        for t, v in course(r):
            if v[0] != "recall_state":
                add(t, PASS)
        for _ in range(4):
            add(cast(r)[0], PASS)
            add(sample(r)[0], PASS)
    clean = [(t, v) for t, v in table.items() if norm(t) not in banned]
    held = set(r.sample(sorted({norm(t) for t, v in clean}), 5000))
    train = [row for row in clean if norm(row[0]) not in held]
    val = [row for row in clean if norm(row[0]) in held]
    assert not {norm(t) for t, v in train} & BLOCK
    return train, val, len(banned) - len(BLOCK)


def pack(rows):
    texts = [t for t, v in rows]
    y = torch.tensor([[labels.index(f) for labels, f in zip(SCHEMA, v, strict=True)] for t, v in rows])
    return (*inputs(texts), y)


@torch.inference_mode()
def score(model, batch):
    model.eval()
    ids, order, y = batch
    parts = []
    for a, b in zip(ids.split(160), order.split(160), strict=True):
        end = int(a.ne(0).sum(1).max())
        parts.append(model(a[:, :end], b[:, :end]))
    tops = [torch.cat(s).softmax(1).max(1) for s in zip(*parts, strict=True)]
    minimum = torch.stack([x.values for x in tops], 1).amin(1)
    pred = torch.stack([x.indices for x in tops], 1)
    exact = pred.eq(y)
    take = (minimum >= 0.965) & pred.ne(0).all(1)
    correct = take & exact.all(1)
    model.train()
    return dict(
        n=len(y),
        heads=exact.sum(0).tolist(),
        both=int(exact.all(1).sum()),
        positive=int(y[:, 0].ne(0).sum()),
        used=int(take.sum()),
        valid=int(correct.sum()),
        false_activation=int((take & y[:, 0].eq(0)).sum()),
    )


def run(
    seed=218257, steps=5400, count=6250, *, name=NAME, gen=draw, parent=PARENT, rate=0.0012, source=()
):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    target = ROOT / "adapters" / (name + ".pt")
    out = ROOT / "results" / ("train_" + name + ".json")
    if target.exists() or out.exists():
        raise FileExistsError(target)
    rows, val, conflict = dataset(seed, count, gen)
    r = Random(seed)
    r.shuffle(rows)
    rows.sort(key=lambda x: len(x[0]))
    val.sort(key=lambda x: len(x[0]))
    stats = dict(
        training=len(rows),
        seed=seed,
        steps=steps,
        draws=count,
        rate=rate,
        batch=92,
        conflicts=conflict,
        counts=Counter("_".join(v) for t, v in rows),
    )
    print(stats, flush=True)
    ids, order, label = pack(rows)
    held = pack(val)
    model = (Moment.warm() if parent == PARENT else Moment.load(parent)).train()
    opt = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.008)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=rate * 0.052)
    start = monotonic()
    history = []
    for step in range(1, steps + 1):
        width = 1800
        lo = r.randint(0, len(ids) - width)
        if r.random() < 0.064:
            lo = r.choice([0, len(ids) - width])
        k = lo + torch.randint(width, (92,))
        end = int(ids[k].ne(0).sum(1).max())
        scores = model(ids[k, :end], order[k, :end])
        loss = sum(F.cross_entropy(a, b) for a, b in zip(scores, label[k].T, strict=True))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if step % 900 == 0 or step == steps:
            point = dict(
                step=step,
                elapsed=round(monotonic() - start, 2),
                loss=round(float(loss.detach()), 6),
                **score(model, held),
            )
            print(point, flush=True)
            history.append(point)
    with target.open("xb") as f:
        torch.save(dict(schema=SCHEMA, model=model.state_dict()), f)
    m = Moment.load(name)
    errors = []
    for code, s in DEV.items():
        for t in s.split("|"):
            hit = m.read(t)
            actual = hit.when + "_" + hit.field if hit else "none_none"
            if actual != code:
                errors.append([t, code, actual])
    print("development", errors, flush=True)
    stats.update(
        history=history,
        parameters=sum(p.numel() for p in model.parameters()),
        development=sum(len(s.split("|")) for s in DEV.values()),
        failures=errors,
        parent=digest(ROOT / "adapters" / (parent + ".pt")),
        sha256=digest(target),
        ledger=sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest(),
        sources={
            n: digest(ROOT / n)
            for n in [
                Path(__file__).name,
                "moment.py",
                "moment_course.py",
                "moment_probes.py",
                "joint_turn_data.py",
                "role_entry_intent.py",
                "response_attitude_fit.py",
                "relationship_affect_fit.py",
                *source,
            ]
        },
    )
    with out.open("x", encoding="utf8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    run()
