"""Train social_subject and transition heads, including changed speaker and unrelated context."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .social_subject_lessons import event, transition
from .social_subject_model import (
    ACTS,
    ATTENTION,
    BACKBONE,
    LABELS,
    NAME,
    OWNERS,
    RESPONSES,
    TOPICS,
    ViewNet,
)
from .timeline import batch_text


def batch(r, size, ledger, categories):
    lines = []
    history = []
    target = []
    while len(lines) < size:
        q, act, owner = event(r)
        if not q or len(q) > 94:
            continue
        topic = r.choice(TOPICS)
        context = r.choice(ATTENTION)
        response, update, ref = transition(act, topic, context)
        categories[act] += 1
        ledger.add(hashlib.sha256(q.encode()).digest())
        lines.append(q)
        history.append([TOPICS.index(topic), ATTENTION.index(context)])
        target.append(
            [ACTS.index(act), OWNERS.index(owner), RESPONSES.index(response), TOPICS.index(update), ref]
        )
    a, b = torch.tensor(history).T
    old = torch.cat((F.one_hot(a, len(TOPICS)), F.one_hot(b, len(ATTENTION))), 1).float()
    return batch_text(lines)[0], old, torch.tensor(target).T


def train(name=NAME, seed=503377, steps=4600, batch_size=36):
    if not name.replace("_", "").isalnum():
        raise ValueError(name)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    r = Random(seed)
    dest = ROOT / "adapters" / (name + ".pt")
    path = ROOT / "results" / ("train_" + name + ".json")
    if path.exists() or dest.exists():
        raise FileExistsError(name)
    net = ViewNet.warm()
    groups = {"new": [], "embedding": [], "tune": []}
    for key, value in net.named_parameters():
        key = (
            "new"
            if key.startswith(("intent.", "owner.", "next."))
            else "embedding"
            if key.startswith("tok.")
            else "tune"
        )
        groups[key].append(value)
    opt = torch.optim.AdamW(
        [
            dict(params=groups[k], lr=rate)
            for k, rate in dict(new=0.003, embedding=0.00088, tune=0.0010).items()
        ],
        foreach=False,
        weight_decay=0.003,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0001)
    ledger = set()
    categories = Counter()
    total = hit = 0
    log = []
    for i in range(1, steps + 1):
        ids, features, gold = batch(r, batch_size, ledger, categories)
        pred = net(ids, features)
        loss = sum(
            w * F.cross_entropy(y, t)
            for w, y, t in zip((1.4, 0.45, 1.0, 0.72, 0.45), pred, gold, strict=True)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        total += batch_size
        hit += int((torch.stack([p.argmax(-1) for p in pred]) == gold).all(0).sum())
        if i % 200 == 0 or i in (1, steps):
            log.append(dict(step=i, loss=round(float(loss.detach()), 5), joint=hit, total=total))
            print(log[-1], flush=True)
            total = hit = 0
    spec = dict(
        name=name,
        parent=BACKBONE,
        parent_sha256=digest(ROOT / "adapters" / (BACKBONE + ".pt")),
        params=sum(p.numel() for p in net.parameters()),
        source={
            p.name: digest(p)
            for p in (
                Path(__file__),
                ROOT / "social_subject_model.py",
                ROOT / "social_subject_lessons.py",
                ROOT / "affective_memory.py",
                ROOT / "affective_extend.py",
            )
        },
        seed=seed,
        steps=steps,
        batch=batch_size,
        kinds=dict(categories),
        distinct=len(ledger),
        training=hashlib.sha256(b"".join(sorted(ledger))).hexdigest(),
        log=log,
    )
    with dest.open("xb") as f:
        torch.save(dict(model=net.state_dict(), labels=LABELS, meta=spec), f)
    path.write_text(json.dumps(dict(spec, sha256=digest(dest)), indent=2) + "\n", encoding="utf8")
    print("done", name, digest(dest), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default=NAME)
    p.add_argument("--steps", type=int, default=4600)
    train(**vars(p.parse_args()))
