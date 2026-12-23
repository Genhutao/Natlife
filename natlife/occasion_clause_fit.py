"""Separate incidental weather and time words inside names from true conditions."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from random import Random
from time import monotonic

import torch

from .concept_train import ROOT
from .continual import digest
from .neural_dialogue import restore
from .occasion_aspect_fit import batch_loss
from .occasion_binding_fit import NAME as PARENT
from .occasion_binding_fit import collision
from .occasion_clauses import clause
from .occasion_model import SCHEMA, OccasionReader
from .occasion_variants import example
from .reading_replay import norm

NAME = "n1_occasion_clauses"


def sample_batch(r, batch):
    rows = []
    while len(rows) < batch:
        if r.random() < 0.44:
            rows.append(clause(r)[0])
        elif r.random() < 0.20:
            rows.extend(collision(r))
        else:
            rows.append(example(r))
    return zip(*rows[:batch], strict=True)


def run(steps=2100, batch=44, seed=372673, threads=2):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = Random(seed)
    directory = ROOT / "adapters"
    dst = directory / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if dst.exists() or report.exists():
        raise FileExistsError(dst)
    refs = (
        "occasion_clause_fit.py",
        "occasion_clauses.py",
        "occasion_hint_fit.py",
        "occasion_binding_fit.py",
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
        [dict(params=old, lr=0.00023), dict(params=fresh, lr=0.00035)], foreach=False, weight_decay=0.006
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000025)
    records = []
    seen = set(training["examples"])
    previous = len(seen)
    del training
    running = Counter()
    for i in range(1, steps + 1):
        rows, omit = sample_batch(rng, batch)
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
