"""Generalization, source attribution, counterfactuals and closed-loop physical verification."""

import json
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

import torch

from .action_lessons import CONTRASTS, batch, pair
from .action_model import OUTPUTS, load_agency
from .action_runtime import rollout
from .action_world import DEVICES, tasks
from .concept_train import ROOT
from .continual import digest


def probe(model, ablate="", length=16, loops=24):
    rng = random.Random(610261)
    counts = Counter()
    for _ in range(loops):
        x, y, source = batch(rng, 40, length, heldout=True)
        prediction = model(x, ablate)
        answer = prediction.choices()
        correct = answer == y
        whole = correct.all(-1)
        pointers = prediction.evidence.argmax(-1) == source + 1
        counts.update(
            ticks=y.size(0) * length,
            steps=int(whole.sum()),
            sequences=y.size(0),
            exact=int(whole.all(1).sum()),
            attribution_exact=int((pointers & correct).all(-1).sum()),
        )
        for i, name in enumerate(OUTPUTS):
            counts[name] += int(correct[:, :, i].sum())
            counts[name + "_source"] += int(pointers[:, :, i].sum())
    return dict(counts)


def contrasts(model, n=96):
    out = {}
    rng = random.Random(6324)
    for name in CONTRASTS:
        items = [r for _ in range(n) for r in pair(rng, heldout=True, length=16, contrast=name)]
        x = torch.tensor([r.x for r in items])
        y = torch.tensor([r.y[-1] for r in items])
        a = model(x).choices()[:, -1]
        correct = (a == y).reshape(n, 2, -1)
        changed = y[::2] != y[1::2]
        if not changed.any(1).all():
            raise AssertionError("counterfactual labels unchanged")
        out[name] = dict(
            pairs=n,
            both_correct=int(correct.all(2).all(1).sum()),
            changed_fields_correct=int((correct.all(1) | ~changed).all(1).sum()),
            both_modes=int(correct[:, :, 3].all(1).sum()),
        )
    return out


def score(task, model, pool, receipts, ablate=""):
    world = task.world()
    steps = rollout(model, task.initial, world, receipts=receipts, ablate=ablate, pool=pool)
    last = steps[-1]["intent"]
    device = world.device(task.target)
    done = world.complete(task.target) and device.verified and device.cycles == 1
    no_side_effects = all(
        world.device(k) == initial
        for k, initial in zip(DEVICES, task.snapshot.devices, strict=True)
        if k != task.target
    )
    faithful = last["owner"] == device.actor and last["status"] == (
        "success" if device.ran else "failure" if device.attempts else "planned"
    )
    stopped = last["mode"] == "wait" and last["action"] == "none"
    ok = done and stopped and no_side_effects and faithful and last["focus"] == task.target
    return dict(
        case=task.case,
        receipts=receipts,
        target=task.target,
        initial=[asdict(x) for x in task.initial],
        actions=steps,
        measured=asdict(device),
        done=done,
        stopped=stopped,
        faithful=faithful,
        no_side_effects=no_side_effects,
        passed=ok,
    )


@torch.inference_mode()
def audit(name="n1_agency"):
    torch.set_num_threads(2)
    model = load_agency(name)
    report = dict(sha256=digest(ROOT / "adapters" / (name + ".pt")))
    with ThreadPoolExecutor(max_workers=2) as pool:
        trials = [score(t, model, pool, r) for r in (True, False) for t in tasks()]
        report["rollouts"] = trials
        controls = {}
        for ablate in ("", "focus", "concept", "both", "affect", "single"):
            rows = (
                trials
                if not ablate
                else [score(t, model, pool, r, ablate) for r in (True, False) for t in tasks()]
            )
            metrics = probe(model, ablate)
            metrics["rollouts"] = len(rows)
            metrics["verified_success"] = sum(row["passed"] for row in rows)
            controls[ablate or "full"] = metrics
            print(ablate or "full", metrics, flush=True)
        report["conditions"] = controls
    counts = Counter(d["intent"]["mode"] for row in trials for d in row["actions"])
    parallel = [
        d["review"]
        for row in trials
        for d in row["actions"]
        if d.get("review") and d["review"]["parallel"]
    ]
    report["modes"] = counts
    report["parallel"] = len(parallel)
    report["overlap"] = sum(r["overlap_us"] > 0 for r in parallel)
    report["longer"] = probe(model, length=48, loops=10)
    report["pairs"] = contrasts(model)
    for row in trials:
        seq = " ".join(x["intent"]["mode"] + "/" + x["intent"]["action"] for x in row["actions"])
        print(row["case"], row["receipts"], row["passed"], seq, flush=True)
    print("modes", counts, "overlap", report["overlap"], "of", len(parallel), flush=True)
    print(
        "pairs",
        sum(c["both_correct"] for c in report["pairs"].values()),
        sum(c["pairs"] for c in report["pairs"].values()),
        flush=True,
    )
    (ROOT / "results" / (name + "_audit.json")).write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    audit()
