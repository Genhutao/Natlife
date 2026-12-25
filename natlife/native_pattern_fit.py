"""Fit a shared reader for dated encounters, with no test histories in the corpus."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from hashlib import sha256
from random import Random

import torch
from torch import nn
from torch.nn import functional as F

from .native_pattern_data import KINDS, excluded, sample
from .native_phase import PhaseTrace
from .native_trace import WIDTH, batch
from .native_trace_fit import (
    REPORT,
    ROOT,
    STORE,
    base,
    digest,
    fingerprint,
    write_report,
)

PARENT = "v10"
SOURCES = (
    "native_pattern_fit.py",
    "native_pattern_data.py",
    "native_trace.py",
    "native_phase.py",
    "native_trace_fit.py",
    "native_encounter.py",
)


def inputs():
    file = STORE / f"native_trace_{PARENT}.pt"
    source = json.loads((REPORT / f"native_trace_fit_{PARENT}.json").read_text("utf8"))
    if digest(file) != source["sha256"]:
        raise ValueError("different root")
    return file, source


def reader():
    file, source = inputs()
    tok, model, _ = base(PhaseTrace)
    parent = torch.load(file, weights_only=True, map_location="cpu")
    model.load_state_dict(parent["state"], strict=True)
    model.role = nn.Linear(WIDTH, len(KINDS))
    for p in (
        model.frame_gain,
        model.shift,
        model.relations,
        model.cue_gain,
        model.sensitivity,
        model.empty,
    ):
        p.requires_grad_(False)
    return tok, model, source["sha256"], parent["ledger"]


def loss_fn(out, cases):
    kind = torch.tensor([KINDS.index(t.intent) for t in cases])
    field = torch.tensor([t.fields for t in cases])
    span = torch.tensor([t.spans for t in cases])
    ce = F.cross_entropy(out.role, kind)
    fields = F.cross_entropy(out.field.flatten(0, 1), field.flatten())
    raw = F.cross_entropy(out.spans.flatten(0, 3), span.flatten(), reduction="none").view(len(cases), -1)
    scales = 1 + 2 * span.flatten(1).ne(0).float()
    pointers = (raw * scales).sum() / scales.sum()
    cost = ce + fields * 1.25 + pointers * 2.5 + 0.48 * raw.amax(-1).mean()
    exact = (
        out.role.argmax(-1).eq(kind)
        & out.field.argmax(-1).eq(field).all(-1)
        & out.spans.argmax(-1).reshape_as(span).eq(span).flatten(1).all(-1)
    )
    return cost, int(exact.sum())


def train(tag, steps=2350, seed=786190, width=40):
    if not tag.isalnum() or min(steps, width) <= 0:
        raise ValueError("invalid run")
    target = STORE / ("pattern_" + tag + ".pt")
    out = REPORT / ("pattern_fit_" + tag + ".json")
    if target.exists() or out.exists():
        raise FileExistsError(tag)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    r = Random(seed)
    tok, net, parent, previous = reader()
    excluded_inputs = excluded()
    prior_matches = {k: len(set(v) & excluded_inputs) for k, v in previous.items()}
    net.train()
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=0.00058)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00004)
    seen = set()
    counts = Counter()
    logs = []
    hits = cumulative = n = 0
    for i in range(1, steps + 1):
        rows = []
        while len(rows) < width:
            t = sample(r)
            fp = fingerprint(t.text)
            if fp in excluded_inputs:
                counts["excluded"] += 1
                continue
            seen.add(fp)
            rows.append(t)
            counts[t.intent] += 1
        data = batch(tok, [x.text for x in rows])
        loss, correct = loss_fn(net(data), rows)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        cumulative += float(loss.detach())
        n += 1
        hits += correct
        if i % 100 == 0 or i in (1, steps):
            log = dict(step=i, loss=round(cumulative / n, 6), exact=round(hits / (width * n), 6))
            print(log, flush=True)
            logs.append(log)
            hits = cumulative = n = 0
    if seen & excluded_inputs:
        raise ValueError("holdout overlap")
    info = dict(
        tag=tag,
        source=PARENT,
        parent=parent,
        steps=steps,
        width=width,
        seed=seed,
        parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),
        counts=counts,
        distinct=len(seen),
        held=len(excluded_inputs),
        parent_overlap=prior_matches,
        ledger=sha256("".join(sorted(seen)).encode()).hexdigest(),
        log=logs,
        sources={f: digest(ROOT / f) for f in SOURCES},
        scope="Five synthetic relation types. Inputs are single messages. Fixed test events and questions excluded from this fitting run, not all neighboring phrasings or other base training. Exact is a training diagnostic only.",
    )
    with target.open("xb") as f:
        torch.save(dict(info=info, state=net.state_dict(), ledger=sorted(seen)), f)
    write_report(out, dict(info, sha256=digest(target)))
    print("done", tag, len(seen), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--tag", required=True)
    cli.add_argument("--steps", type=int, default=2350)
    cli.add_argument("--seed", type=int, default=786190)
    cli.add_argument("--width", type=int, default=40)
    train(**vars(cli.parse_args()))
