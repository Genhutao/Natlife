"""Learn to map independently verified oral paraphrases to concept addresses.

The teacher supplies alternative language only. The synthetic objects and their
bindings are regenerated locally. No user logs or evaluation worlds are inputs.
"""

import argparse
import hashlib
import json
import sqlite3
from collections import Counter
from random import Random

from . import clue_lessons
from .concept_train import ROOT
from .continual import digest
from .cue_distill import joint, normalized
from .growth_language import EDGES, GrowthEncoder
from .sprout_lessons import target, word
from .studio_collect import HOME
from .timeline import symbols


def split(rows):
    # Keep entire requests separate and purge overlapping normalized phrasings.
    bins = {"train": [], "holdout": []}
    labels = {}
    for uid, act, s in rows:
        key = normalized(s)
        labels.setdefault(key, set()).add(act)
        part = "holdout" if int(hashlib.sha256(uid.encode()).hexdigest()[:8], 16) % 7 == 0 else "train"
        bins[part].append((act, s))
    seen = set()
    out = {}
    for part in ("holdout", "train"):
        out[part] = []
        for act, s in bins[part]:
            key = normalized(s)
            if key in seen or len(labels[key]) != 1:
                continue
            seen.add(key)
            out[part].append([act, s])
    return out


def snapshot(path):
    if path.exists():
        return json.loads(path.read_text(encoding="utf8"))
    db = sqlite3.connect((HOME / "usage.sqlite3").resolve().as_uri() + "?mode=ro", uri=True, timeout=20)
    try:
        parts = split(joint(db))
    finally:
        db.close()
    if len(parts["train"]) < 500 or len(parts["holdout"]) < 50:
        raise ValueError("need larger snapshot")
    path.write_text(json.dumps(parts, ensure_ascii=False), encoding="utf8")
    return parts


def realize(r, row):
    act, s = row
    for _ in range(30):
        x = word(r)
        y = target(r, act) if act in EDGES else word(r)
        if x == y or not 0 < len(list(symbols(x))) <= 8 or not 0 < len(list(symbols(y))) <= 8:
            continue
        text = ""
        bounds = [(), ()]
        for c in s:
            if c not in "甲乙":
                text += c
                continue
            i = int(c == "乙")
            v = (x, y)[i]
            if act != "plain":
                bounds[i] = (len(text), len(text) + len(v))
            text += v
        if len(list(symbols(text))) <= 94:
            return text, act, bounds, False
    raise ValueError("oversized sample")


class Course:
    __name__ = "natlife.spoken_cues"

    def __init__(self, rows):
        self.rows = rows

    def sample(self, r):
        if r.random() < 0.51:
            return clue_lessons.sample(r)
        return realize(r, r.choice(self.rows))


def evaluate(name, rows):
    model = GrowthEncoder.load(name)
    joint_hit = Counter()
    match = Counter()
    totals = Counter()
    for j in range(0, len(rows), 24):
        batch = rows[j : j + 24]
        outputs = model.parse([x[0] for x in batch])
        for (text, label, spans, _), d in zip(batch, outputs, strict=True):
            act = d.act if d.confidence >= 0.81 else "plain"
            expected = [text[slice(*span)] if span else "" for span in spans]
            totals[label] += 1
            if act == label:
                match[label] += 1
                if label == "plain" or [d.subject, d.value] == expected:
                    joint_hit[label] += 1
    return dict(
        n=len(rows),
        acts=sum(match.values()),
        exact=sum(joint_hit.values()),
        by_type={k: [joint_hit[k], match[k], v] for k, v in totals.items()},
    )


def run(name, steps):
    import torch

    from .sprout_train import train

    torch.set_num_threads(2)
    if not name.startswith("n1_sprout_") or not name.replace("_", "").isalnum():
        raise ValueError("invalid name")
    parent = "n1_sprout_clues"
    path = HOME / (name + ".json")
    parts = snapshot(path)
    r = Random(35719)
    benchmark = [realize(r, row) for row in parts["holdout"] for _ in range(2)]
    info = dict(
        snapshot=digest(path),
        train=len(parts["train"]),
        heldout=len(parts["holdout"]),
        before=evaluate(parent, benchmark),
    )
    print(info, flush=True)
    candidate = ROOT / "adapters" / (name + ".pt")
    if not candidate.exists():
        train(
            name=name, base=parent, steps=steps, seed=439328, data=Course(parts["train"]), rate=0.000196
        )
    info.update(sha256=digest(candidate), after=evaluate(name, benchmark))
    print(info["after"], flush=True)
    (ROOT / "results" / ("spoken_" + name + ".json")).write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="n1_sprout_spoken")
    p.add_argument("--steps", type=int, default=8400)
    run(**vars(p.parse_args()))
