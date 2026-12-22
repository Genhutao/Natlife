"""Train the current-event model on generated directed relations."""

import argparse
import json
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .participant_frame_lessons import sample
from .participant_net import ACTS, EDIT, FAMILY, LABELS, Reader, batch


def objective(model, rows):
    ids = batch([z.text for z in rows])
    family, edit, act, offsets, pov, pronouns = model(ids)
    targets = (
        torch.tensor([FAMILY.index(z.family) for z in rows]),
        torch.tensor([EDIT.index(z.edit) for z in rows]),
        torch.tensor([ACTS.index(z.act) for z in rows]),
        torch.tensor([z.bounds for z in rows]),
        torch.tensor([z.persons for z in rows]),
    )
    loss = 0.0
    joint = torch.ones(len(rows), dtype=torch.bool)
    for scores, target, weight in zip(
        (family, edit, act, offsets, pov), targets, (0.85, 0.75, 1.1, 2.75, 0.65), strict=True
    ):
        ce = F.cross_entropy(scores.flatten(0, -2), target.flatten(), reduction="none")
        if target.ndim > 1:
            ce *= 1 + 0.9 * target.flatten().gt(0)
        loss += weight * ce.mean()
        joint &= scores.argmax(-1).eq(target).reshape(len(rows), -1).all(1)
    mentioned = torch.tensor([z.presence for z in rows], dtype=torch.float32)
    loss += 0.38 * F.binary_cross_entropy_with_logits(
        pronouns, mentioned, pos_weight=torch.tensor([6.0, 6.0])
    )
    joint &= pronouns.gt(0).eq(mentioned.bool()).all(-1)
    return loss, joint


def save(model, name):
    path = ROOT / "adapters" / (name + ".pt")
    tmp = path.with_suffix(".pending")
    torch.save({"labels": LABELS, "model": model.state_dict()}, tmp)
    tmp.replace(path)
    return digest(path)


def train(name, steps, seed, base, size, rate, curriculum="base"):
    generate = sample
    if curriculum == "compose":
        from .participant_frame_compose import sample as generate
    if curriculum == "footing":
        from .participant_frame_footing import sample as generate
    if curriculum == "vary":
        from .participant_frame_vary import sample as generate
    if (
        not name.startswith("n1_participant_frames")
        or not name.replace("_", "").isalnum()
        or name == base
    ):
        raise ValueError(name)
    if (ROOT / "adapters" / (name + ".pt")).exists():
        raise FileExistsError(name)
    torch.set_num_threads(1 if curriculum == "footing" else 2)
    torch.set_num_interop_threads(1)
    r = Random(seed)
    torch.manual_seed(seed)
    model = (Reader.load(base) if base else Reader.warm()).train()
    opt = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.012)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000068)
    info = dict(
        name=name,
        base=base or "n1_polarity/embedding",
        seed=seed,
        steps=steps,
        batch=size,
        rate=rate,
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        sources={
            k: digest(ROOT / (k + ".py"))
            for k in ("participant_net", "participant_frame_train", "participant_frame_lessons")
        },
        updates=[],
    )
    info["sources"][generate.__module__] = digest(ROOT / (generate.__module__.split(".")[-1] + ".py"))
    print(info, flush=True)
    clock = monotonic()
    right = total = 0
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        rows = [generate(r) for _ in range(size)]
        loss, hits = objective(model, rows)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.25, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        right += int(hits.sum())
        total += size
        if step in (1, 50) or step % 250 == 0 or step == steps:
            item = dict(
                step=step,
                seconds=round(monotonic() - clock, 1),
                loss=round(float(loss.detach()), 5),
                correct=right,
                n=total,
            )
            info["updates"].append(item)
            print(item, flush=True)
            right = total = 0
        if step % 1000 == 0 and step < steps:
            save(model, name + "_draft")
    info["sha256"] = save(model, name)
    (ROOT / "results" / ("participant_frame_train_" + name + ".json")).write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="n1_participant_frames")
    ap.add_argument("--steps", default=5200, type=int)
    ap.add_argument("--seed", default=229617, type=int)
    ap.add_argument("--base", default="")
    ap.add_argument("--size", default=40, type=int)
    ap.add_argument("--rate", default=0.0017, type=float)
    ap.add_argument("--curriculum", choices=("base", "vary", "compose", "footing"), default="base")
    train(**vars(ap.parse_args()))
