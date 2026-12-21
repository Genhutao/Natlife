"""Paired intervention on the same frozen question paraphrases and the same checkpoint.

No program is run in this diagnostic. The labels are known procedures from the practice
corpus, so exact recovery measures wording transfer only, never independent coding.
"""

import argparse
import json
from collections import Counter
from hashlib import sha256

import torch

from .compositional_code import load_contextual
from .concept_train import ROOT
from .continual import digest
from .program_connectivity import drop_relations
from .program_provenance import known
from .program_train import split


def evaluate(model, questions, expected, batch=12):
    if not questions or len(questions) != len(expected):
        raise ValueError("unexpected ablation coverage")

    def generate():
        return [
            r for i in range(0, len(questions), batch) for r in model.generate(questions[i : i + batch])
        ]

    full = generate()
    with drop_relations(model):
        bypassed = generate()
    totals = Counter(
        samples=len(questions), intact=0, bypassed=0, changed=0, only_intact=0, only_bypassed=0
    )
    for a, b, want in zip(full, bypassed, expected, strict=True):
        x = a == (want, True)
        y = b == (want, True)
        totals["intact"] += x
        totals["bypassed"] += y
        totals["changed"] += a != b
        totals["only_intact"] += x and not y
        totals["only_bypassed"] += y and not x
    return dict(totals)


def run(name):
    torch.set_num_threads(2)
    path = ROOT / f"adapters/{name}.pt"
    report = json.loads((ROOT / f"results/train_{name}.json").read_text(encoding="utf8"))
    if digest(path) != report["sha256"]:
        raise ValueError("model identity changed")
    held = split()[1]
    q, p = zip(*held, strict=True)
    training = list(known(name))
    if set(q) & {s for s, _, _ in training} or set(p) - {t for _, t, _ in training}:
        raise ValueError("rewrites no longer held out")
    model = load_contextual(path)
    result = evaluate(model, q, p)
    result.update(
        sha256=report["sha256"], corpus=sha256(json.dumps(held, ensure_ascii=False).encode()).hexdigest()
    )
    (ROOT / f"results/ablation_{name}.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=("n1_variety", "n1_linked"))
    run(**vars(parser.parse_args()))
