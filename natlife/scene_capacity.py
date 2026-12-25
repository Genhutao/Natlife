"""Read-only accounting for the initial Adhara2 dialogue distillation cohorts."""

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import torch

from .continual import digest, grow_from
from .distill import messages_to_prompt_ids
from .scene_batch import merge, objective, project
from .studio_collect import HOME
from .studio_train import split_for

ROOT = Path(__file__).resolve().parent
TYPES = ("studio1", "studio2", "long2")


def inventory(train, dev):
    db = sqlite3.connect((HOME / "usage.sqlite3").resolve().as_uri() + "?mode=ro", uri=True)
    try:
        db.execute("begin")
        grades = dict(db.execute("select level,payload from accepted where version='judge1'"))
        candidates = Counter()
        coverage = Counter()
        families = set()
        for uid, version, family, s in db.execute(
            "select uid,version,family,payload from accepted where version in ('studio1','studio2','long2')"
        ):
            turns = json.loads(s)
            if version != "long2":
                if uid not in grades:
                    candidates["awaiting_review"] += 1
                    continue
                g = json.loads(grades[uid])
                if not (
                    g["total"] == len(turns) and 4 <= g["quality"] <= 5 and 1 <= g["keep"] <= len(turns)
                ):
                    candidates["rejected"] += 1
                    continue
                turns = turns[: g["keep"]]
            families.add(family)
            split = split_for(turns)
            candidates[split + "_scenes"] += 1
            candidates[split + "_turns"] += len(turns)
            key = (
                "both"
                if uid in train and uid in dev
                else "train"
                if uid in train
                else "holdout"
                if uid in dev
                else "absent"
            )
            coverage[split + "_to_" + key] += 1
        return dict(by_eligibility=candidates, families=len(families), uid_presence=coverage)
    finally:
        db.close()


def rows():
    stats = Counter()
    packs = defaultdict(list)
    checksums = {}
    train = set()
    dev = set()
    for rank in range(64, 177, 16):
        name = "studio" + str(rank)
        d = json.loads((ROOT / "results" / ("train_" + name + ".json")).read_text("utf8"))
        for side in ("train", "holdout"):
            p = HOME / (name + "." + side + ".jsonl")
            h = digest(p)
            if h != d[side]["sha256"]:
                raise ValueError("data hash mismatch " + p.name)
            checksums[p.name] = h
            with p.open(encoding="utf8") as stream:
                for raw in stream:
                    x = json.loads(raw)
                    m = x["meta"]
                    if m["source"] not in TYPES:
                        continue
                    if side == "holdout":
                        dev.add(m["scene"])
                        continue
                    train.add(m["scene"])
                    packs[name, m["scene"]].append(x)
                    stats["prefix_examples"] += 1
                    stats["separate_input_positions"] += x["n"] - 1
    if train & dev:
        raise ValueError("shared scene identifiers across splits")
    count = Counter()
    sample = {}
    for group in packs.values():
        group.sort(key=lambda r: len(r["messages"]))
        # Some older replays sampled the same row more than once. Keep
        # every draw in the accounting, sharing only one copy's history.
        unique = []
        for row in group:
            if (
                unique
                and unique[-1]["messages"] == row["messages"]
                and unique[-1]["target"] == row["target"]
            ):
                stats["additional_replay_draws"] += 1
                stats["shared_input_positions"] += row["n"] - 1
            else:
                unique.append(row)
        group = unique
        for a, b in zip(group, group[1:]):
            expected = [*a["messages"], dict(role="assistant", content=a["target"])]
            if b["messages"][: len(expected)] != expected:
                raise ValueError("not a single causal chain")
        m = group[-1]["meta"]
        size = group[-1]["n"] - 1
        stats["shared_input_positions"] += size
        stats["snapshot_scenes"] += 1
        count[m["family"]] += 1
        if 3 <= len(group) <= 8 and size <= 512:
            sample.setdefault(m["family"], group)
    if not sample:
        raise ValueError("missing sample")
    return dict(
        history=stats, by_family=count, checksums=checksums, inventory=inventory(train, dev)
    ), sample


@torch.inference_mode()
def compare(model, sample):
    from neural.tokenizer import EOS_ID, PAD_ID

    metrics = []
    for i, (k, items) in enumerate(sorted(sample.items())):
        pairs = []
        for a in items:
            p = messages_to_prompt_ids(model.tokenizer, a["messages"])
            t = model.tokenizer.encode(a["target"], allow_special=False) + [EOS_ID]
            if len(p) + len(t) != a["n"]:
                raise ValueError("tokenizer drift")
            pairs.append((p, t))
        independent = [merge([p]) for p in pairs]
        shared = [merge(pairs)]
        logits = {}
        elapsed = {}
        groups = {"shared": shared, "independent": independent}
        for mode in ("shared", "independent") if i % 2 else ("independent", "shared"):
            before = perf_counter()
            logits[mode] = project(model.model, groups[mode], PAD_ID)
            elapsed[mode] = perf_counter() - before
        a = logits["independent"]
        b = logits["shared"]
        err = float((a - b).abs().max())
        delta = abs(float(objective(a, independent)) - float(objective(b, shared)))
        metrics.append(
            dict(
                family=k,
                turns=len(items),
                targets=len(a),
                different_top1=int((a.argmax(-1) != b.argmax(-1)).sum()),
                max_logit_error=err,
                mean_loss_difference=delta,
                seconds=elapsed,
            )
        )
        print(k, len(items), err, delta, flush=True)
    return metrics


def run(tag):
    from fusion.frozen import FrozenAdhara

    if not tag.isalnum():
        raise ValueError(tag)
    path = ROOT / "results" / ("scene_capacity_" + tag + ".json")
    if path.exists():
        raise FileExistsError(path)
    report, sample = rows()
    print(report["history"], report["inventory"], flush=True)
    p = ROOT / "adapters" / "studio192.pt"
    cfg = json.loads((ROOT / "results" / "train_studio192.json").read_text("utf8"))
    if digest(p) != cfg["sha256"]:
        raise ValueError("adapter drift")
    fw = FrozenAdhara(threads=4).load()
    if fw.digest_before != cfg["base"]:
        raise ValueError("base drift")
    params = grow_from(fw.model, p, cfg["rank"], cfg["alpha"])
    if sum(t.numel() for t in params) != cfg["trainable"]:
        raise ValueError("wrong rank")
    fw.model.eval()
    tests = compare(fw, sample)
    report.update(
        base=cfg["base"],
        adapter=cfg["sha256"],
        sources={
            s: digest(ROOT / s)
            for s in (
                "scene_batch.py",
                "scene_capacity.py",
                "continual.py",
                "studio_train.py",
                "distill.py",
            )
        },
        results=tests,
        torch=str(torch.__version__),
        threads=4,
        scope="Initial studio64..176 language subsets only. Inventory uses accepted scene IDs, not unique semantics. One qualifying 3-8 turn training scene per family for forward numerical comparisons. CPU eval, independent prefixes right-padded together versus one shared sequence, excluding tokenization. No optimization or live memory. Timings are descriptive, not projected training speed.",
    )
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    run(**vars(parser.parse_args()))
