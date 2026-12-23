"""CPU-only training. Run python -m natlife.practical_fit to create the optional reader."""

import argparse
import hashlib
import json
import os
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .practical_lesson import UTTERANCES, sample, voice_course
from .practical_model import (
    FRAMES,
    LABELS,
    ROOT,
    SCHEMA,
    WEIGHTS,
    Policy,
    Reader,
    Voice,
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit_voice():
    rows, actions, sentences = voice_course()
    assert tuple(UTTERANCES) == FRAMES and len(set(actions)) == len(actions)
    alphabet = ("", *sorted(set("".join(sentences))))
    width = max(map(len, sentences)) + 1
    decoder = Voice(len(actions), alphabet, width)
    policy = Policy(len(actions))
    codes = torch.arange(len(sentences))
    targets = torch.tensor(
        [[alphabet.index(c) for c in s] + [0] * (width - len(s)) for s in sentences]
    )
    domains, limits, earlier, acts = torch.tensor(rows).T
    opt = torch.optim.AdamW([*policy.parameters(), *decoder.parameters()], lr=0.012)
    for step in range(400):
        opt.zero_grad(set_to_none=True)
        logits = decoder(codes)
        decision = policy(domains, limits, earlier)
        ce = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="none")
        loss = (ce * (1 + 2 * targets.flatten().ne(0))).mean() + F.cross_entropy(
            decision, acts
        )
        loss.backward()
        opt.step()
        if step >= 80 and step % 10 == 0:
            with torch.no_grad():
                if torch.equal(decoder(codes).argmax(-1), targets) and torch.equal(
                    policy(domains, limits, earlier).argmax(-1), acts
                ):
                    return {
                        "policy": policy.state_dict(),
                        "voice": decoder.state_dict(),
                        "actions": actions,
                        "alphabet": alphabet,
                        "width": width,
                    }, {
                        "steps": step + 1,
                        "policies": len(acts),
                        "phrases": len(sentences),
                    }
    raise RuntimeError("speech or policy training did not converge exactly")


def loss_and_hits(model, batch, hide):
    ids = model.encode([x.text for x in batch])
    if hide:
        ids.masked_fill_(ids.ne(0) & (torch.rand(ids.shape) < hide), 1)
    labels = [
        torch.tensor([group.index(x.labels[i]) for x in batch])
        for i, group in enumerate(LABELS)
    ]
    labels.append(torch.tensor([x.bounds for x in batch]))
    exact = torch.ones(len(batch), dtype=torch.bool)
    *predictions, tags = model(ids)
    pos = torch.arange(1, ids.size(1) + 1)[None, None]
    start, end = labels[-1][:, ::2, None], labels[-1][:, 1::2, None]
    inside = ((pos >= start) & (pos <= end)).long()
    per_char = (inside[:, 0] + 2 * inside[:, 1]).masked_fill(ids.eq(0), -100)
    losses = [0.85 * F.cross_entropy(tags.flatten(0, 1), per_char.flatten())]
    for score, target, weight in zip(
        predictions, labels, (1.4, 0.55, 1.0, 0.65, 1.9), strict=True
    ):
        ce = F.cross_entropy(
            score.flatten(0, -2),
            target.flatten(),
            reduction="none",
            label_smoothing=0.0008 if target.ndim == 1 else 0.0,
        )
        if target.ndim == 2:
            ce = ce * (1 + target.flatten().ne(0))
        losses.append(ce.mean() * weight)
        exact &= score.argmax(-1).eq(target).reshape(len(batch), -1).all(-1)
    return sum(losses), int(exact.sum())


def train(steps=4900, size=32, seed=281711, rate=0.0018, replace=False):
    if WEIGHTS.exists() and not replace:
        raise FileExistsError(
            f"{WEIGHTS} already exists. Use --replace to overwrite this checkpoint."
        )
    if min(steps, size, rate) <= 0:
        raise ValueError("steps, size and learning rate must be positive")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    r = Random(seed)
    start = monotonic()
    print(f"training n1_practical on CPU, pid={os.getpid()}", flush=True)
    vocabulary = {
        c: i
        for i, c in enumerate(
            sorted({c for _ in range(18000) for c in sample(r).text}), 2
        )
    }
    model = Reader(vocabulary)
    extras, speech = fit_voice()
    opt = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00014)
    stats = {
        "seed": seed,
        "steps": steps,
        "size": size,
        "rate": rate,
        "vocab": len(vocabulary),
        "params": sum(v.numel() for v in model.parameters())
        + sum(v.numel() for k in ("policy", "voice") for v in extras[k].values()),
        "speech_course_exact": speech,
        "log": [],
        "sources": {
            k: digest(ROOT / f"practical_{k}.py") for k in ("lesson", "fit", "model")
        },
    }
    hits = total = 0
    for i in range(1, steps + 1):
        rows = [sample(r) for _ in range(size)]
        opt.zero_grad(set_to_none=True)
        loss, exact = loss_and_hits(model, rows, 0.037 if i < 0.87 * steps else 0.016)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5, error_if_nonfinite=True)
        opt.step()
        sch.step()
        hits += exact
        total += size
        if i == 1 or i % 250 == 0 or i == steps:
            status = {
                "step": i,
                "time": round(monotonic() - start, 2),
                "loss": round(float(loss.detach()), 5),
                "exact": hits,
                "count": total,
            }
            print(status, flush=True)
            stats["log"].append(status)
            hits = total = 0
    tmp = WEIGHTS.with_name("practical.pending")
    torch.save(
        {"reader": model.state_dict(), "vocab": vocabulary, "schema": SCHEMA, **extras},
        tmp,
    )
    tmp.replace(WEIGHTS)
    stats["sha256"] = digest(WEIGHTS)
    (ROOT / "results" / "train_n1_practical.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", default=4900, type=int)
    parser.add_argument("--size", default=32, type=int)
    parser.add_argument("--seed", default=281711, type=int)
    parser.add_argument("--rate", default=0.0018, type=float)
    parser.add_argument("--replace", action="store_true")
    train(**vars(parser.parse_args()))
