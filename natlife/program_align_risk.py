"""Calibrate copying risk using old course folds. No generation or execution.

This is a diagnostic on teacher prefixes. It never changes the sealed tree1
writer, and does not read any functional regression or evaluation artifact.
"""

from __future__ import annotations

import argparse
import json
from random import Random

import torch
from torch import nn
from torch.nn import functional as F

from . import program_shadow as inner
from .continual import digest
from .program_actions_run import hashed
from .program_align_data import collect, frozen_features
from .program_align_fit import ROOT, manifest, path
from .program_align_lowmem import checkpoint
from .program_align_probe import batches
from .program_align_run import load_writer, require
from .program_binder_fit import save_new
from .program_binder_run import load
from .program_repair_fit import drafts
from .program_rephrase_course import training

SEED = 739157
PROBE = 384
LIMITS = (512, 256, 384)
KINDS = ("shadow", "nearby")
RETAIN = 0.95
WIDTH = 14


def partitions(ordered, blocked, groups, sizes):
    """Keep previously consumed rows out and never split a family-connected fold."""
    if len(groups) != 3 or len(sizes) != 3 or min(sizes) < 1:
        raise ValueError("expected three nonempty groups")
    all_keys = set().union(*groups)
    require(len(all_keys) == sum(map(len, groups)), "fold overlap")
    require(
        set(ordered) == all_keys and len(ordered) == len(all_keys),
        "missing fold member",
    )
    require(0 <= blocked < len(ordered), "invalid prior exclusion")
    remaining = ordered[blocked:]
    chosen = [
        [k for k in remaining if k in group][:n]
        for group, n in zip(groups, sizes, strict=True)
    ]
    require(
        list(map(len, chosen)) == list(sizes), "not enough unused programs per fold"
    )
    return chosen


def course(parent, report):
    source, meta = manifest()
    require(source == report["origin"], "changed ancestry")
    spec = meta["manifest"]
    train, info = training(spec["seed"], spec["copies"])
    require(info == spec, "old course changed")
    shadow, stamps = drafts(meta["shadow"]["tag"], train, info)
    require(stamps == meta["shadow"]["receipts"], "shadow evidence changed")
    checkpoint()
    ordered = sorted(shadow, key=lambda k: hashed([report["seed"], k]))
    used = report["stats"]["selected"]
    require(
        hashed(ordered[:used]) == report["stats"]["selection"], "pointer split drift"
    )
    prior_probe = load(path(report["tag"], f"_probe{PROBE}.json", report=True))
    require(
        prior_probe["model"] == report["sha256"]
        and prior_probe["selection"] == hashed(ordered[used : used + PROBE])
        and prior_probe["count"] == PROBE,
        "previous diagnostic selection drift",
    )
    groups, canonical = inner.partitions(train)
    members = []
    for index in range(3):
        _, held = inner.split(groups, canonical, index)
        members.append({hashed(code) for code in held})
    selected = partitions(ordered, used + PROBE, members, LIMITS)
    codes = {s: hashed(c) if c is not None else None for s, c in canonical.items()}
    for fold, keys in enumerate(selected):
        checkpoint()
        chosen = set(keys)
        rows = [r for r in groups[fold] if codes[r[1]] in chosen]
        subset = {k: shadow[k] for k in keys}
        data, stats = collect(rows, subset, parent, SEED, len(keys), checkpoint)
        require(stats["selected"] == len(keys), "unexpected alias drop")
        yield data, stats


def evidence(scores, draft, states):
    """Features can be computed with a single known prefix and a completed draft."""
    p = scores.softmax(-1)
    winner = p.argmax(-1)
    index = (winner - 1).clamp_min(0)
    gathered = draft.gather(1, index[:, :, None].expand(-1, -1, draft.size(2)))
    candidate = gathered[:, :, 0]
    earlier = F.pad(draft[:, :-1, 0], (1, 0), value=1).gather(1, index)
    top = p.topk(2, dim=-1).values
    probability = (p[:, :, 1:] * draft[:, None, :, 0].eq(candidate[:, :, None])).sum(-1)
    entropy = -(p * p.clamp_min(1e-9).log()).sum(-1)
    offset = torch.arange(states.size(1), device=states.device)[None]
    displacement = (index - offset).abs().float()
    features = [
        p[:, :, 0],
        top[:, :, 0],
        top[:, :, 1],
        probability,
        entropy,
        displacement.log1p(),
        displacement.eq(0).float(),
        earlier.eq(states[:, :, 0]).float(),
        (gathered[:, :, 4] - index).clamp_min(0).float().log1p(),
        torch.isfinite(scores[:, :, 1:]).sum(-1).float().log1p(),
        draft[:, :, 0].gt(1).sum(-1, keepdim=True).expand_as(index).float().log1p(),
    ]
    for c in (1, 2, 3):
        features.append(
            (states[:, :, c].ne(0) & states[:, :, c].eq(gathered[:, :, c])).float()
        )
    return torch.stack(features, dim=-1), winner, candidate


@torch.no_grad()
def samples(network, rows, kind):
    features, labels, shifted = [], [], []
    parent = network.parent.net
    for x, _, draft, gold, states, actions in batches(
        rows, network.parent.vocab, kind, Random(SEED)
    ):
        checkpoint()
        head = network.head
        memory = head.prepare(draft, parent.context(draft[:, :, :4]))
        scores = head.scores(memory, states, *frozen_features(parent, x, states))
        x, pointer, candidate = evidence(scores, draft, states)
        picked = pointer.gt(0) & gold.ge(0)
        features.append(x[picked])
        labels.append(candidate.eq(actions)[picked])
        moved = gold.gt(0) & gold.ne(torch.arange(1, gold.size(1) + 1)[None])
        shifted.append((moved & pointer.eq(gold))[picked])
    return torch.cat(features), torch.cat(labels), torch.cat(shifted)


def calibrate(groups, keep=RETAIN):
    """Largest common cutoff preserving the chosen fraction on both calibration controls."""
    if not 0 < keep <= 1:
        raise ValueError("invalid retention")
    thresholds = []
    for p, correct in groups:
        positives = p[correct].sort().values
        if not len(positives):
            raise ValueError("no positive calibration examples")
        thresholds.append(float(positives[int(len(positives) * (1.0 - keep))]))
    return min(thresholds)


def measure(p, correct, moved, threshold):
    copied = p.ge(threshold)
    return {
        "selected": len(p),
        "retained": int(copied.sum()),
        "right": int(correct.sum()),
        "right_retained": int((correct & copied).sum()),
        "wrong": int((~correct).sum()),
        "wrong_retained": int((~correct & copied).sum()),
        "right_shifted": int(moved.sum()),
        "right_shifted_retained": int((moved & copied).sum()),
        "brier": round(float((p - correct.float()).square().mean()), 6),
    }


def fit(data):
    x = torch.cat([data[k][0] for k in KINDS])
    y = torch.cat([data[k][1] for k in KINDS]).float()
    mean, std = x.mean(0), x.std(0).clamp_min(0.05)
    x = (x - mean) / std
    net = nn.Sequential(nn.Linear(WIDTH, 24), nn.SiLU(), nn.Linear(24, 1))
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.006, weight_decay=0.003, foreach=False
    )
    for _ in range(10):
        checkpoint()
        for i in torch.randperm(len(x)).split(768):
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(net(x[i]).flatten(), y[i])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
    return net.eval().requires_grad_(False), mean, std


def run(tag):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    print("free MiB", checkpoint(starting=True), flush=True)
    out = path(tag, "_risk.json", report=True)
    dest = path(tag, "_risk.pt")
    if out.exists() or dest.exists():
        raise FileExistsError(tag)
    sources = {
        name: digest(ROOT / name)
        for name in (
            "program_align_risk.py",
            "program_align_probe.py",
            "program_align_lowmem.py",
            "program_align_run.py",
        )
    }
    network = load_writer(tag)
    report = load(path(tag, "_training.json", report=True))
    splits = course(network.parent, report)
    stats = []
    rows, group = next(splits)
    stats.append(group)
    net, mean, std = fit({k: samples(network, rows, k) for k in KINDS})

    def predict(data):
        x, y, moved = data
        score = net((x - mean) / std).flatten().sigmoid()
        require(torch.isfinite(score).all(), "nonfinite risk")
        return score, y, moved

    rows, group = next(splits)
    stats.append(group)
    calibration = {k: predict(samples(network, rows, k)) for k in KINDS}
    cutoff = calibrate([(p, y) for p, y, _ in calibration.values()])
    print("frozen cutoff", cutoff, flush=True)
    rows, group = next(splits)
    stats.append(group)
    check = {k: predict(samples(network, rows, k)) for k in (*KINDS, "identity")}
    splits.close()
    description = {
        "protocol": "Three disjoint old-course folds. Frozen parent saw these programs. "
        "No execution, no effect on sealed answers. Diagnostic only.",
        "seed": SEED,
        "threads": 1,
        "parent": report["sha256"],
        "partitions": stats,
        "excluded_probe": PROBE,
        "minimum_calibration_retention": RETAIN,
        "threshold": cutoff,
        "features": WIDTH,
        "sources": sources,
        "calibration": {k: measure(*v, cutoff) for k, v in calibration.items()},
        "held": {k: measure(*v, cutoff) for k, v in check.items()},
    }
    require(all(digest(ROOT / k) == v for k, v in sources.items()), "source drift")
    require(digest(path(tag, ".pt")) == report["sha256"], "pointer drift")
    save_new(
        {"weights": net.state_dict(), "mean": mean, "std": std, "report": description},
        dest,
    )
    with out.open("x", encoding="utf8") as f:
        json.dump(
            {**description, "sha256": digest(dest)}, f, ensure_ascii=False, indent=2
        )
    print("held", description["held"], out.name, digest(out), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    run(**vars(p.parse_args()))
