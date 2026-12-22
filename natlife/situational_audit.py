"""Replay training text generation without reading any private logs or checkpoints."""

import json
from hashlib import sha256
from random import Random
from unicodedata import normalize

import torch

from .concept_train import ROOT
from .continual import digest


def signature(text):
    form = "".join(c for c in normalize("NFKC", text) if c.isalnum()).casefold()
    return sha256(form.encode("utf8")).hexdigest()


def inventory(tag, make):
    from .situational_lessons import comparison

    report = json.loads((ROOT / "results" / f"train_{tag}.json").read_text(encoding="utf8"))
    for name, target in report["source"].items():
        if name.startswith("situational") and digest(ROOT / name) != target:
            raise ValueError(f"cannot reconstruct altered curriculum {name}")
    r = Random(report["seed"])
    seen = set()
    for _ in range(report["steps"]):
        for _ in range(report["batch"]):
            row = make(r)
            seen.add(signature(row.text))
            if row.goal:
                seen.add(signature(row.goal))
            if row.constraint:
                seen.add(signature(row.constraint))
        for _ in range(report["batch"]):
            comparison(r)
    return seen


def replay():
    from .situational_augment import varied
    from .situational_lessons import sample

    torch.set_num_threads(1)
    seen = set()
    for tag, make in [("n1_situational", sample), ("n1_situational_varied", varied)]:
        seen.update(inventory(tag, make))
        print(tag, len(seen), flush=True)
    target = ROOT / "adapters" / "n1_situational_audit.txt"
    target.write_text("\n".join(sorted(seen)) + "\n", encoding="ascii")


if __name__ == "__main__":
    replay()
