"""Warm the current-utterance encoder, learn actions separately from their objects."""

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
from .imitation import NAME, SCHEMA, Imitation
from .imitation_course import BLOCK, DEV, PASS, draw
from .joint_turn_data import lessons
from .moment import LIMIT, PARENT, inputs
from .moment_course import draw as time_draw
from .moment_course import norm
from .moment_fit import score
from .relationship_activity_fit import examples as relations
from .response_attitude_fit import sample
from .role_entry_intent import examples as cast


def dataset(seed, count):
    r = Random(seed)
    table = {}
    banned = set(BLOCK)

    def add(t, v):
        if not 0 < len(t) <= LIMIT:
            return
        key = norm(t)
        if key in banned:
            return
        if t in table and table[t] != v:
            banned.add(key)
        else:
            table[t] = v

    for i in range(count):
        for t, v in draw(r):
            add(t, v)
        if i % 6 == 0:
            for fn in (time_draw, relations):
                for t, _ in fn(r):
                    add(t, PASS)
            for (t, _), v in lessons(r):
                add(t, PASS)
            for _ in range(6):
                add(sample(r)[0], PASS)
                add(cast(r)[0], PASS)
    allowed = [(t, v) for t, v in table.items() if norm(t) not in banned]
    keys = sorted({norm(t) for t, v in allowed})
    held = set(r.sample(keys, min(5000, len(keys) // 10)))
    return (
        [(t, v) for t, v in allowed if norm(t) not in held],
        [(t, v) for t, v in allowed if norm(t) in held],
    )


def pack(rows):
    return (
        *inputs([t for t, v in rows]),
        torch.tensor(
            [[choices.index(a) for choices, a in zip(SCHEMA, v, strict=True)] for t, v in rows]
        ),
    )


def run(seed=403826, steps=4400, count=3500):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    target = ROOT / "adapters" / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if target.exists() or report.exists():
        raise FileExistsError(target)
    train, val = dataset(seed, count)
    r = Random(seed)
    r.shuffle(train)
    train.sort(key=lambda row: len(row[0]))
    val.sort(key=lambda row: len(row[0]))
    info = dict(
        seed=seed,
        steps=steps,
        draws=count,
        training=len(train),
        labels=Counter("_".join(v) for t, v in train),
        protected=len(BLOCK),
    )
    print(info, flush=True)
    ids, order, y = pack(train)
    held = pack(val)
    net = Imitation.warm().train()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0011, weight_decay=0.008)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000055)
    start = monotonic()
    history = []
    for step in range(1, steps + 1):
        w = 1700
        lo = r.randint(0, len(ids) - w)
        if r.random() < 0.05:
            lo = r.choice([0, len(ids) - w])
        i = lo + torch.randint(w, (92,))
        end = int(ids[i].ne(0).sum(1).max())
        scores = net(ids[i, :end], order[i, :end])
        loss = sum(F.cross_entropy(z, t) for z, t in zip(scores, y[i].T, strict=True))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step % 900 == 0 or step == steps:
            point = dict(
                step=step,
                elapsed=round(monotonic() - start, 2),
                loss=round(float(loss.detach()), 6),
                **score(net, held),
            )
            print(point, flush=True)
            history.append(point)
    with target.open("xb") as f:
        torch.save(dict(schema=SCHEMA, model=net.state_dict()), f)
    model = Imitation.load()
    errors = []
    for code, examples in DEV.items():
        for t in examples.split("|"):
            v = model.read(t)
            guess = "_".join((v.action, v.sound)) if v else "pass_none"
            if guess != code:
                errors.append([t, code, guess])
    print("dev", errors)
    info.update(
        history=history,
        parameters=sum(p.numel() for p in model.parameters()),
        development=sum(len(s.split("|")) for s in DEV.values()),
        failures=errors,
        parent=digest(ROOT / "adapters" / (PARENT + ".pt")),
        sha256=digest(target),
        ledger=sha256(json.dumps(train, ensure_ascii=False).encode()).hexdigest(),
        sources={
            n: digest(ROOT / n)
            for n in [
                Path(__file__).name,
                "imitation.py",
                "imitation_course.py",
                "moment.py",
                "moment_fit.py",
                "moment_course.py",
                "joint_turn_data.py",
                "role_entry_intent.py",
                "response_attitude_fit.py",
                "relationship_activity_fit.py",
            ]
        },
    )
    with report.open("x", encoding="utf8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    run()
