"""Replay native concept lessons while learning new phrasings. No profile examples."""

import argparse
import json
from random import Random

import torch

from . import clue_lessons, growth_lessons, sprout_lessons, terse_lessons
from .concept_train import ROOT
from .continual import digest
from .cue_distill import normalized
from .spoken_cues import evaluate, realize, snapshot
from .sprout_train import train
from .studio_collect import HOME


def partition(old, new):
    # A later teacher batch can duplicate a surface previously assigned to
    # training. Keep both directions of the historical boundary immutable.
    old_keys = {normalized(text) for part in old.values() for _, text in part}
    seen = set(old_keys)
    out = {"train": list(old["train"]), "original": list(old["holdout"]), "novel": []}
    for key, dest in (("holdout", "novel"), ("train", "train")):
        for pair in new[key]:
            word = normalized(pair[1])
            if word not in seen:
                seen.add(word)
                out[dest].append(pair)
    return out


class Course:
    __name__ = "natlife.balanced_cues"

    def __init__(self, rows):
        self.rows = rows

    def sample(self, r):
        p = r.random()
        if p < 0.32:
            return realize(r, r.choice(self.rows))
        if p < 0.53:
            return growth_lessons.sample(r)
        if p < 0.72:
            return sprout_lessons.sample(r)
        if p < 0.80:
            return terse_lessons.sample(r)
        return clue_lessons.sample(r)


def assess(sets, versions):
    return {k: {model: evaluate(model, rows) for model in versions} for k, rows in sets.items()}


def run(name, steps):
    if not name.startswith("n1_sprout_") or not name.replace("_", "").isalnum():
        raise ValueError("invalid checkpoint")
    torch.set_num_threads(2)
    base = "n1_sprout_clues"
    recent = "n1_sprout_spoken"
    prior = HOME / (recent + ".json")
    next_file = HOME / (name + ".json")
    parts = partition(snapshot(prior), snapshot(next_file))
    if len(parts["novel"]) < 128:
        raise ValueError("too few new phrasings")
    sets = {}
    for kind, seed in (("original", 35719), ("novel", 611234)):
        rng = Random(seed)
        sets[kind] = [realize(rng, row) for row in parts[kind] for _ in range(2)]
    for kind, source in (
        ("terse", growth_lessons),
        ("dialogue", sprout_lessons),
        ("modifiers", clue_lessons),
    ):
        rng = Random(618082)
        sets[kind] = [source.sample(rng) for _ in range(750)]
    file = ROOT / "adapters" / (name + ".pt")
    info = dict(
        snapshot=[digest(p) for p in (prior, next_file)], sizes={k: len(v) for k, v in parts.items()}
    )
    print(info, flush=True)
    if not file.exists():
        train(
            name=name,
            base=base,
            steps=steps,
            seed=125628,
            data=Course(parts["train"]),
            rate=0.000147,
            stable_addresses=True,
        )
    info.update(sha256=digest(file), evaluations=assess(sets, [base, recent, name]))
    for k, row in info["evaluations"].items():
        print(k, [m["exact"] for m in row.values()], row[base]["n"], flush=True)
    (ROOT / "results" / ("balanced_" + name + ".json")).write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="n1_sprout_balanced")
    p.add_argument("--steps", type=int, default=11200)
    run(**vars(p.parse_args()))
