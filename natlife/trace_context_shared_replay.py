"""Regenerate every accepted training sample from the recorded seed.

Checks the original example and label stream, the normalized membership
ledger, fresh entity exclusions and complete utterance exclusions. No model
forward pass or gradient step is performed.
"""

import argparse
import json
from collections import Counter
from hashlib import sha256
from random import Random
from time import monotonic

import torch

from .continual import digest
from .neural_dialogue import restore
from .trace_context_audit import ROOT, output, save
from .trace_context_shared_fit import batch, exclusions, materials


def replay(tag, shared):
    if not shared.startswith("n1_trace_context_shared_") or not shared.replace("_", "").isalnum():
        raise ValueError("wrong model name")
    dest = output(tag)
    path = ROOT / "results" / ("train_" + shared + ".json")
    run = json.loads(path.read_text(encoding="utf8"))
    file = ROOT / "adapters" / (shared + ".pt")
    if materials() != run["sources"] or digest(file) != run["sha256"]:
        raise ValueError("changed training materials")
    rng = Random(run["seed"])
    words, tests = exclusions()
    full, dev = set(), set()
    history = sha256()
    validation = sha256()
    counts = Counter()
    start = monotonic()
    for _ in range(24):
        batch(rng, 64, dev, tests | dev, words, validation, Counter())
    rejected = tests | dev
    for step in range(1, 1 + run["steps"]):
        batch(rng, run["width"], full, rejected, words, history, counts)
        if step % 600 == 0:
            print(step, len(full), round(monotonic() - start, 1), flush=True)
    hashes = sha256(b"".join(sorted(full))).hexdigest()
    stored = sha256(restore(shared)["hashes"].numpy()).hexdigest()
    comparisons = {
        "unique": len(full) == run["unique"],
        "ledger": hashes == run["ledger"] == stored,
        "supervision": history.hexdigest() == run["training_sha256"],
        "validation": validation.hexdigest() == run["validation_sha256"],
        "counts": counts == run["counts"],
        "terms": sha256("\n".join(words).encode()).hexdigest() == run["excluded_entities_sha256"],
        "heldout": not (full & tests),
        "unseen_dev": not (full & dev),
    }
    if not all(comparisons.values()) or materials() != run["sources"]:
        raise ValueError(comparisons)
    save(
        dest,
        {
            "model": shared,
            "manifest": digest(path),
            "checkpoint": digest(file),
            "source": digest(ROOT / "trace_context_shared_replay.py"),
            "sources": run["sources"],
            "passed": comparisons,
            "counts": counts,
            "unique": len(full),
            "draws": run["steps"] * run["width"],
            "excluded_entities": len(words),
            "excluded_utterances": len(tests),
            "validation_size": len(dev),
            "ledger": hashes,
            "training_sha256": history.hexdigest(),
            "scope": "Current added weights only. Exact sample, act, span and event metadata regenerated from seed. "
            "This does not establish that the previous encoder never saw a named entity in unrelated material.",
        },
    )
    print(comparisons, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--shared", required=True)
    torch.set_num_threads(1)
    replay(**vars(parser.parse_args()))
