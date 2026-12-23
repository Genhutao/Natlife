"""Train the occasion projection and grade token boundaries with a fixed label space."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from random import Random
from time import monotonic

import torch
import torch.nn.functional as F

from .concept_train import ROOT
from .continual import digest
from .neural_dialogue import restore
from .occasion_model import NAME as PARENT
from .occasion_model import SCHEMA, OccasionReader
from .occasion_variants import example
from .reading_replay import norm
from .timeline import batch_text

NAME = "n1_occasion_aspect"


def batch_loss(model, examples, rate, omit):
    words, labels, spans = zip(*examples, strict=True)
    ids = batch_text(words)[0]
    labels = torch.tensor(labels)
    spans = torch.tensor(spans)
    starts = spans[:, ::2]
    ends = spans[:, 1::2]
    t = torch.arange(ids.size(1))[None, :, None]
    region = (t >= starts[:, None]) & (t <= ends[:, None]) & starts[:, None].gt(0)
    tags = (region * torch.arange(1, 6)).sum(-1).masked_fill(ids.lt(8), -100)
    if ids.size(1) > 96 or tags.max() > 5:
        raise ValueError("invalid spans")
    drop = torch.tensor(omit)
    valid = drop.gt(0)
    idx = torch.arange(len(drop))[valid]
    if not tags[idx, drop[valid]].eq(4).all():
        raise ValueError("outside activity")
    tags[idx, drop[valid]] = 0
    noisy = ids.masked_fill(ids.ge(8) & (torch.rand(ids.shape) < rate), 3)
    *heads, ptr, inside = model(noisy)
    loss = sum(
        w * F.cross_entropy(y, labels[:, i])
        for i, (y, w) in enumerate(zip(heads, (1.6, 1.4, 1.3, 1.0, 1.0), strict=True))
    )
    weight = 1.0 + spans.ne(0).float() * 5
    local = F.cross_entropy(ptr.transpose(1, 2), spans, reduction="none")
    loss += 5.0 * (weight * local).sum() / weight.sum()
    loss += 1.25 * F.cross_entropy(
        inside.transpose(1, 2), tags, weight=torch.tensor([0.46, 1.0, 1.0, 1.0, 1.0, 1.0])
    )
    with torch.no_grad():
        pred = torch.stack([h.argmax(-1) for h in heads], 1)
        exact = pred.eq(labels).all(-1) & ptr.argmax(-1).eq(spans).all(-1)
        stats = Counter(
            n=len(words),
            exact=int(exact.sum()),
            modes=int(pred[:, 0].eq(labels[:, 0]).sum()),
            position=int(ptr.argmax(-1).eq(spans).all(-1).sum()),
            date=int(pred[:, 2].eq(labels[:, 2]).sum()),
            irrelevant=int((labels[:, 0] == 0).sum()),
            false_write=int(((labels[:, 0] == 0) & (pred[:, 0] > 0) & (pred[:, 0] <= 3)).sum()),
        )
    return loss, stats


def run(steps=9200, batch=44, seed=154682, threads=2):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = Random(seed)
    directory = ROOT / "adapters"
    dst = directory / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if dst.exists() or report.exists():
        raise FileExistsError(dst)
    refs = (
        "occasion_lessons.py",
        "occasion_model.py",
        "occasion_fit.py",
        "occasion_aspect_fit.py",
        "occasion_variants.py",
        "lexical_reader.py",
        "spoken_fit.py",
    )
    sources = {k: digest(ROOT / k) for k in refs}
    start = monotonic()
    net = OccasionReader.load(PARENT)
    training = restore(PARENT)
    for k, v in training["meta"]["sources"].items():
        if digest(ROOT / k) != v:
            raise ValueError("changed parent")
    net.train()
    parameters = list(net.named_parameters())
    fresh = [p for k, p in parameters if k.split(".")[0] in ("cats", "absent", "select", "inside")]
    old = [p for k, p in parameters if all(p is not q for q in fresh)]
    opt = torch.optim.AdamW(
        [dict(params=old, lr=0.00048), dict(params=fresh, lr=0.00078)], foreach=False, weight_decay=0.006
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00006)
    records = []
    seen = set(training["examples"])
    previous = len(seen)
    del training
    running = Counter()
    for i in range(1, steps + 1):
        rows, omit = zip(*(example(rng) for _ in range(batch)), strict=True)
        seen.update(sha256(norm(text).encode()).hexdigest() for text, _, _ in rows)
        loss, stats = batch_loss(net, rows, 0.015 if i < steps * 0.81 else 0.004, omit)
        running.update(stats)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if i == 1 or i % 250 == 0 or i == steps:
            row = dict(
                step=i,
                loss=round(float(loss.detach()), 6),
                elapsed=round(monotonic() - start, 2),
                **running,
            )
            print(row, flush=True)
            records.append(row)
            running = Counter()
    if sources != {k: digest(ROOT / k) for k in refs}:
        raise ValueError("changed course")
    info = dict(
        name=NAME,
        steps=steps,
        batch=batch,
        seed=seed,
        parent=digest(directory / (PARENT + ".pt")),
        parent_seen=previous,
        trainable=sum(p.numel() for p in net.parameters()),
        high_rate_params=sum(p.numel() for p in fresh),
        sources=sources,
        seen=len(seen),
        ledger=sha256("".join(sorted(seen)).encode()).hexdigest(),
        log=records,
    )
    with dst.open("xb") as f:
        torch.save(dict(schema=SCHEMA, model=net.state_dict(), meta=info, examples=sorted(seen)), f)
    report.write_text(json.dumps(dict(info, sha256=digest(dst)), indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--threads", type=int, default=2)
    run(**vars(cli.parse_args()))
