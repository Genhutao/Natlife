"""Pointer-only holdout diagnostics on old teaching programs. No program execution."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from copy import deepcopy
from random import Random

import torch

from .continual import digest
from .program_actions_run import hashed
from .program_align_data import collect, frozen_features, labels, pairs, views
from .program_align_fit import ROOT, manifest, path
from .program_align_lowmem import checkpoint
from .program_align_run import load_writer, require
from .program_binder import pad, vector
from .program_binder_run import load
from .program_repair_fit import drafts
from .program_rephrase_course import training

KEYS = ("absolute", "node_only", "subtree")


def selection(shadow, seed, trained, limit):
    keys = sorted(shadow, key=lambda k: hashed([seed, k]))
    if not 0 < limit <= len(keys) - trained:
        raise ValueError("insufficient unused programs")
    return keys[:trained], keys[trained : trained + limit]


def holdout(parent, report, limit):
    origin, meta = manifest()
    require(origin == report["origin"], "pointer ancestry drift")
    spec = meta["manifest"]
    train, info = training(spec["seed"], spec["copies"])
    require(info == spec, "course drift")
    checkpoint()
    shadow, receipts = drafts(meta["shadow"]["tag"], train, info)
    require(receipts == meta["shadow"]["receipts"], "shadow drift")
    seed = report["seed"]
    old, new = selection(shadow, seed, report["stats"]["selected"], limit)
    require(hashed(old) == report["stats"]["selection"], "old selection drift")
    require(not set(old).intersection(new), "pointer fitting overlap")
    rows, stats = collect(train, shadow, parent, seed, len(old) + len(new), checkpoint)
    require(stats["selection"] == hashed(old + new), "probe selection drift")
    return rows[len(old) :], hashed(new)


def absolute(scores):
    """Same-index baseline with the identical legal slot and padding mask."""
    t = torch.arange(1, scores.size(1) + 1, device=scores.device)
    positions = t[None].expand(scores.size(0), -1)
    valid = t.lt(scores.size(2)).unsqueeze(0)
    candidate = scores.gather(2, positions.clamp_max(scores.size(2) - 1)[:, :, None])
    return positions.masked_fill(~valid | ~candidate.squeeze(-1).isfinite(), 0)


def counts(predicted, target, actions, draft, alternate):
    valid = target.ge(0)
    positions = torch.arange(1, target.size(1) + 1, device=target.device)[None]
    matches = target.gt(0)
    shifted = matches & target.ne(positions)
    same = matches & ~shifted
    missing = target.eq(0)
    chosen = torch.nn.functional.pad(draft[:, :, 0], (1, 0)).gather(1, predicted)
    copied = predicted.gt(0) & valid
    correct = predicted.eq(target)
    result = {
        "valid": valid,
        "exact": valid & correct,
        "shifted": shifted,
        "shifted_correct": shifted & correct,
        "same": same,
        "same_correct": same & correct,
        "missing": missing,
        "abstain_correct": missing & correct,
        "copied": copied,
        "wrong_action": copied & chosen.ne(actions),
        "different_across_forms": predicted.ne(alternate) & valid,
    }
    return Counter({key: int(mask.sum()) for key, mask in result.items()})


def batches(samples, vocab, kind, rng, size=6):
    nearby = pairs(samples)
    indexes = sorted(range(len(samples)), key=lambda i: len(samples[i].target))
    for offset in range(0, len(indexes), size):
        group = indexes[offset : offset + size]
        x, alt, drafts, targets, states, actions = [], [], [], [], [], []
        for i in group:
            row = samples[i]
            if kind == "nearby":
                if not nearby[i]:
                    continue
                draft = samples[rng.choice(nearby[i])].target
            elif kind == "shadow":
                draft = row.shadow
            elif kind == "identity":
                draft = row.target
            else:
                raise ValueError("unknown control")
            a, b = views(row.forms, rng)
            x.append(vector(a, vocab))
            alt.append(vector(b, vocab))
            drafts.append(draft)
            targets.append(labels(row.target, draft))
            states.append(row.states)
            actions.append(row.target[:, 0])
        if states:
            context = pad(states)
            y = pad(targets).masked_fill(context[:, :, 0].eq(0), -1)
            yield pad(x), pad(alt), pad(drafts), y, context, pad(actions)


@torch.inference_mode()
def inspect(network, rows, seed):
    parent = network.parent.net
    complete = network.head
    local = deepcopy(complete)
    # Same parameters. Remove only the contribution of the subtree average.
    local.tree.weight[:, local.key.out_features :].zero_()
    report = {}
    for kind in ("shadow", "nearby", "identity"):
        stats = {key: Counter() for key in KEYS}
        examples = 0
        for batch in batches(rows, network.parent.vocab, kind, Random(seed)):
            checkpoint()
            x, alt, draft, y, states, actions = batch
            examples += len(x)
            context = parent.context(draft[:, :, :4])
            features = [frozen_features(parent, t, states) for t in (x, alt)]
            for name, head in (("node_only", local), ("subtree", complete)):
                memory = head.prepare(draft, context)
                scores = [head.scores(memory, states, *f) for f in features]
                first, second = [score.argmax(-1) for score in scores]
                stats[name].update(counts(first, y, actions, draft, second))
                if name == "subtree":
                    index = absolute(scores[0])
                    stats["absolute"].update(counts(index, y, actions, draft, index))
        report[kind] = {
            "examples": examples,
            "counts": {k: dict(v) for k, v in stats.items()},
        }
        print(kind, examples, report[kind]["counts"]["subtree"], flush=True)
    return report


def run(tag, limit):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print("free MiB", checkpoint(starting=True), flush=True)
    out = path(tag, f"_probe{limit}.json", report=True)
    if out.exists():
        raise FileExistsError(out)
    script = ROOT / "program_align_probe.py"
    stamp = digest(script)
    report = load(path(tag, "_training.json", report=True))
    network = load_writer(tag)
    rows, selection_stamp = holdout(network.parent, report, limit)
    data = {
        "protocol": "Teaching-side pointer holdout. The frozen repair parent has seen these programs. "
        "Teacher prefixes and approximate alignment labels, no execution or task score.",
        "model": report["sha256"],
        "selection": selection_stamp,
        "count": len(rows),
        "training_selection": report["stats"]["selection"],
        "script": stamp,
        "threads": 1,
        "stats": inspect(network, rows, report["seed"] + 1),
    }
    require(
        stamp == digest(script) and report["sha256"] == digest(path(tag, ".pt")),
        "probe drift",
    )
    with out.open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(out.name, digest(out), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("tag")
    cli.add_argument("--limit", type=int, default=384)
    run(**vars(cli.parse_args()))
