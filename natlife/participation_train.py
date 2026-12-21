"""Replay the original speaking curriculum while learning about speech acts and fresh concepts."""

import json
import time
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .floor_observation import audit, lesson
from .framing_train import lesson as interpretation
from .timeline import batch_text
from .turntaking import load_floor
from .turntaking_phrases import examples


def train(steps=1650):
    torch.set_num_threads(1)
    seed = 626443
    torch.manual_seed(seed)
    rng = Random(seed)
    base = load_floor("n1_attendance")
    net = load_floor("n1_listening")
    net.encoder.train()
    opt = torch.optim.AdamW(net.encoder.parameters(), lr=0.000115)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.000021)
    spoken = list(examples(False))

    def item():
        chance = rng.random()
        if chance < 0.25:
            return rng.choice(spoken)
        if chance < 0.69:
            return lesson(rng)
        while True:
            line, what, ref, form = interpretation(rng)
            if form == "short":
                return line, "limit"
            if (
                form != "plain"
                or what
                in (
                    "affection",
                    "interests",
                    "understand",
                    "company",
                    "food",
                    "warmth",
                    "compliment",
                    "definition",
                    "aspiration",
                    "ability",
                    "limits",
                    "about",
                )
                or what.startswith("enact_")
            ):
                return line, "ordinary"

    report = dict(
        seed=seed,
        batch=48,
        steps=steps,
        source=digest(Path(__file__)),
        parents=[digest(ROOT / "adapters" / (s + ".pt")) for s in ("n1_attendance", "n1_listening")],
        log=[],
    )
    start = time.monotonic()
    for i in range(1, steps + 1):
        batch = [item() for _ in range(48)]
        ids, l = batch_text([x for x, y in batch])
        y = torch.tensor([net.cues.index(v) for x, v in batch])
        with torch.no_grad():
            old = base.encoder(ids, l)[0]
        ids.masked_fill_((torch.rand(ids.shape) < 0.045) & (ids >= 8), 3)
        x, _, aux = net.encoder(ids, l)
        align = (old.argmax(-1) == y).float() * F.cross_entropy(
            x / 1.8, (old / 1.8).softmax(-1), reduction="none"
        )
        loss = F.cross_entropy(x, y, label_smoothing=0.015) + 0.003 * aux + 0.45 * align.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.encoder.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if i in (1, steps) or i % 250 == 0:
            row = dict(
                step=i, seconds=round(time.monotonic() - start, 1), loss=round(float(loss.detach()), 5)
            )
            report["log"].append(row)
            print(row, flush=True)
    result = audit(net.eval())
    path = ROOT / "adapters/n1_participation.pt"
    torch.save(dict(cues=net.cues, actions=net.actions, model=net.state_dict()), path)
    report.update(after=result, sha256=digest(path))
    print(result, flush=True)
    (ROOT / "results/train_n1_participation.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    train()
