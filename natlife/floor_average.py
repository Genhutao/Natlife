"""Average a parent and the subsequent interval training checkpoint without a second inference pass."""

import json

import torch

from .concept_train import ROOT
from .continual import digest
from .turntaking import load_floor
from .turntaking_phrases import examples


@torch.inference_mode()
def average():
    torch.set_num_threads(1)
    a = load_floor("n1_turns")
    b = load_floor("n1_interval")
    if a.cues != b.cues or a.actions != b.actions:
        raise ValueError("floor inventory mismatch")
    for (key, u), (label, v) in zip(a.named_parameters(), b.named_parameters(), strict=True):
        if key != label:
            raise ValueError("bad alignment")
        u.lerp_(v, 0.5)
    test = list(examples(True))
    pred = [a.cues[idx] for idx in a.distribution([x for x, y in test]).argmax(-1).tolist()]
    hits = sum(int(x == y or (x == "ack" and y == "hear")) for (_, x), y in zip(test, pred, strict=True))
    target = ROOT / "adapters" / "n1_handoff.pt"
    torch.save(dict(cues=a.cues, actions=a.actions, model=a.state_dict()), target)
    parents = {k: digest(ROOT / "adapters" / (k + ".pt")) for k in ("n1_turns", "n1_interval")}
    data = dict(
        parents=parents,
        weight=0.5,
        sha256=digest(target),
        heldout=dict(correct=hits, total=len(test), predictions=pred),
    )
    (ROOT / "results" / "train_n1_handoff.json").write_text(json.dumps(data, indent=2), encoding="utf8")
    print(hits, len(test))


if __name__ == "__main__":
    average()
