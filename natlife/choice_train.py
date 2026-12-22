"""Rank-elastic Adhara2 dialogue adaptation with local, paired interventions."""

import argparse
import json
import random
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

from . import choice_lesson
from .concept_train import ROOT
from .continual import digest, fit
from .reading_replay import keys, norm
from .reading_train import fingerprint
from .studio_collect import HOME
from .studio_train import examples

PARENTS = ("studio64", "studio80", "studio96", "studio112", "studio128", "studio144", "studio160")


def group_pairs(rows, encoded):
    buckets = defaultdict(list)
    single = []
    for row, example in zip(rows, encoded, strict=True):
        meta = row["meta"]
        if meta.get("contrast"):
            buckets[meta["contrast"]].append((meta["side"], example))
        else:
            single.append(example)
    pairs = []
    for key, group in sorted(buckets.items()):
        group.sort(key=lambda x: x[0])
        if [i for i, _ in group] != [0, 1]:
            raise ValueError(("incomplete contrast", key))
        a, b = group[0][1], group[1][1]
        if a[0] == b[0] or a[1] == b[1]:
            raise ValueError("indistinguishable pair")
        pairs.append((a, b))
    if not pairs:
        raise ValueError("missing contrasts")
    return pairs, single


def bundle(siblings, tok):
    prefix = [norm(x.turns[0][0]) for x in siblings]
    if len(set(prefix)) != 2:
        raise ValueError("siblings with identical opening")
    scene = fingerprint(sorted(prefix))
    rows = []
    for k, story in enumerate(siblings):
        parts = list(examples(story.rows(), tok, 384))
        if len(parts) != len(story.turns):
            raise ValueError("incomplete scene")
        for j, row in enumerate(parts):
            sig = story.signatures[j]
            if sig and (sig not in row["target"] or row["target"] == siblings[1 - k].turns[j][1]):
                raise ValueError(("invalid contrast", story))
            row["meta"] = dict(
                source="trajectory",
                family=story.family,
                scene=scene,
                side=k,
                step=j,
                contrast=f"{scene}/{j}" if sig else "",
            )
            rows.append(row)
    return prefix, scene, rows


def read(path):
    with path.open(encoding="utf8") as f:
        for s in f:
            yield json.loads(s)


def make(tag, seed=241297, worlds=1464, chat=3520, reading=1520):
    from .model import load_bytebpe_tokenizer

    rng = random.Random(seed)
    tok = load_bytebpe_tokenizer()
    report = dict(
        seed=seed,
        worlds=worlds,
        chat=chat,
        reading=reading,
        course=digest(Path(choice_lesson.__file__)),
        source=digest(Path(__file__)),
        implementation=digest(Path(__file__).with_name("continual.py")),
        ancestors={},
    )
    occupied = set()
    held = set()
    for name in PARENTS:
        for part in ("train", "holdout"):
            path = HOME / (name + "." + part + ".jsonl")
            arr = {keys(row)[0] for row in read(path)}
            occupied.update(arr)
            if part == "holdout":
                held.update(arr)
            report["ancestors"][path.name] = digest(path)
    split = {"train": [], "holdout": []}
    report["duplicate_groups_skipped"] = 0
    for serial in range(worlds):
        siblings = choice_lesson.pair(serial, seed)
        prefix, scene, rows = bundle(siblings, tok)
        if occupied.intersection(prefix):
            report["duplicate_groups_skipped"] += 1
            continue
        occupied.update(prefix)
        bucket = "holdout" if int(scene[:8], 16) % 11 == 0 else "train"
        split[bucket].extend(rows)

    for source, n in (("studio144", chat), ("studio160", reading)):
        eligible = [
            e
            for e in read(HOME / (source + ".train.jsonl"))
            if e["n"] <= 384 and keys(e)[0] not in held and "contrast" not in e["meta"]
        ]
        split["train"].extend(rng.sample(eligible, n))
    for part, rows in split.items():
        rng.shuffle(rows)
        dest = HOME / (tag + "." + part + ".jsonl")
        data = "".join(json.dumps(e, ensure_ascii=False, sort_keys=True) + "\n" for e in rows).encode()
        if dest.exists() and dest.read_bytes() != data:
            raise FileExistsError(dest)
        dest.write_bytes(data)
        report[part] = dict(
            items=len(rows),
            tokens=sum(e["n"] for e in rows),
            longest=max(e["n"] for e in rows),
            multiturn=sum(len(e["messages"]) > 1 for e in rows),
            sources=dict(Counter(e["meta"]["source"] for e in rows)),
            changed=sum(bool(e["meta"].get("contrast")) for e in rows),
            families=dict(
                Counter(e["meta"]["family"] for e in rows if e["meta"]["source"] == "trajectory")
            ),
            sha256=digest(dest),
        )
    a = {keys(x)[0] for x in split["train"]}
    b = {keys(x)[0] for x in split["holdout"]}
    if a & b or a & held:
        raise ValueError("shared opening across partitions")
    return report


def run(tag, prepare=False):
    from .student_audit import audit

    if not tag.isalnum():
        raise ValueError(tag)
    path = ROOT / "adapters" / (tag + ".pt")
    if path.exists():
        raise FileExistsError(path)
    report = make(tag)
    print("data", report, flush=True)
    if prepare:
        return
    ck = Path("natlife/adapters/studio160.pt")
    arch = ROOT / "results" / ("free_" + tag + "_" + ck.stem + ".json")
    if arch.exists():
        cached = json.loads(arch.read_text(encoding="utf8"))
        if (cached["data"], cached["sha256"]) != (report["holdout"]["sha256"], digest(ck)):
            raise ValueError("incorrect comparison")
    else:
        subprocess.run(
            [sys.executable, "-B", "-u", "-m", "natlife.student_audit", tag, str(ck)], check=True
        )
    report["training"] = fit(
        (HOME / (tag + ".train.jsonl")).relative_to(ROOT.parent),
        path.relative_to(ROOT.parent),
        parent=ck,
        rank=176,
        epochs=1,
        lr=0.0000105,
        batch_size=2,
        seed=673547,
        threads=4,
        recovery_interval=150,
        contrast=0.24,
    )
    (ROOT / "results" / ("train_" + tag + ".json")).write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )
    print("trained", report["training"], flush=True)
    audit(tag)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--prepare", action="store_true")
    run(**vars(p.parse_args()))
