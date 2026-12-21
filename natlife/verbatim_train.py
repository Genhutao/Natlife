"""Train both intent and exact inclusive endpoints. Model selection uses synthetic examples, not user logs."""

import argparse
import json
import time
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .neural_dialogue import restore
from .verbatim import ACTS, Verbatim, encode
from .verbatim_lessons import ANNOUNCE, lesson


def minibatch(r, n):
    texts, states, cls, a, b = zip(*(lesson(r) for _ in range(n)), strict=True)
    return (
        encode(texts),
        torch.tensor(states, dtype=torch.float32),
        torch.tensor(cls),
        torch.tensor(a),
        torch.tensor(b),
    )


@torch.inference_mode()
def validate(model, r):
    hits = torch.zeros(len(ACTS), 3, dtype=torch.long)
    for _ in range(32):
        ids, state, y, a, b = minibatch(r, 64)
        pred, spans = model(ids, state)
        conf, guess = pred.softmax(-1).max(-1)
        left, right = spans.softmax(1).unbind(2)
        i, j = left.argmax(-1), right.argmax(-1)
        p = left.max(-1).values * right.max(-1).values
        take = (conf >= 0.82) & ((guess != 1) | ((p >= 0.58) & (i <= j)))
        guess = guess * take
        correct = (guess == y) & ((y != 1) | ((a == i) & (b == j)))
        hits[:, 0] += torch.bincount(y, minlength=len(ACTS))
        hits[:, 1] += torch.bincount(y[correct], minlength=len(ACTS))
        hits[:, 2] += torch.bincount(guess[~correct], minlength=len(ACTS))
    return {k: row for k, row in zip(ACTS, hits.tolist(), strict=True)}


def train(name="n1_verbatim", seed=517083, steps=5400, batch=32):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    r = Random(seed)
    letters = sorted(set("".join(ANNOUNCE.values())))
    ack = torch.tensor([ACTS.index(k) for k in ANNOUNCE])
    tokens = torch.full((len(ack), 32), -100, dtype=torch.long)
    for i, s in enumerate(ANNOUNCE.values()):
        row = [1 + letters.index(c) for c in s] + [0]
        tokens[i, : len(row)] = torch.tensor(row)
    model = Verbatim(letters)
    with torch.no_grad():
        model.tok.weight.copy_(restore("n1_sprout_clues")["model"]["tok_emb.weight"])
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00015)
    stats = dict(
        sources={
            p.name: digest(p)
            for p in (Path(__file__), ROOT / "verbatim_lessons.py", ROOT / "verbatim.py")
        },
        seed=seed,
        steps=steps,
        batch=batch,
        parameters=sum(v.numel() for v in model.parameters()),
        progress=[],
    )
    t = time.monotonic()
    for i in range(1, steps + 1):
        x, s, y, a, b = minibatch(r, batch)
        logits, spans = model(x, s)
        loss = F.cross_entropy(logits, y)
        sel = a >= 0
        if sel.any():
            loss = loss + 0.64 * (
                F.cross_entropy(spans[sel, :, 0], a[sel]) + F.cross_entropy(spans[sel, :, 1], b[sel])
            )
        loss = loss + 0.08 * F.cross_entropy(model.announce(ack).transpose(1, 2), tokens)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if i == 1 or i % 250 == 0 or i == steps:
            row = dict(step=i, loss=round(loss.item(), 5), elapsed=round(time.monotonic() - t, 1))
            stats["progress"].append(row)
            print(row, flush=True)
        if i in (1800, steps):
            path = ROOT / "adapters" / (name + ("_early" if i < steps else "") + ".pt")
            tmp = path.with_suffix(".part")
            torch.save(dict(model=model.state_dict(), labels=ACTS, alphabet=letters), tmp)
            tmp.replace(path)
            scores = validate(model, Random(817918))
            print(scores, flush=True)
    stats.update(
        sha256=digest(path),
        dev=scores,
        scope="Rows per predicted act report target count, correct count, erroneous predictions. Shared generator only.",
    )
    (ROOT / "results" / ("train_" + name + ".json")).write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="n1_verbatim")
    p.add_argument("--steps", type=int, default=5400)
    train(**vars(p.parse_args()))
