"""Fine tune the N1 scene reader and a conditional copy head using synthetic text."""

import argparse
import json
from itertools import product
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .role_continuity_lessons import REPLIES, sample
from .role_continuity_model import GROUPS, PRESENTATION, SCHEMA, Reader
from .role_goal_plan import Speller, vector
from .verbatim import encode


def loss_for(model, rows):
    ids = encode([row.text for row in rows])
    ids = ids.masked_fill((torch.rand(ids.shape) < 0.025) & ids.ne(0), 1)
    targets = [
        torch.tensor([labels.index(getattr(r, k)) for r in rows])
        for labels, k in zip(GROUPS, ("intent", "obstacle", "mood"), strict=True)
    ]
    targets.append(torch.tensor([row.bounds for row in rows]))
    correct = torch.ones(len(rows), dtype=torch.bool)
    loss = 0
    for logits, expected, weight in zip(model(ids), targets, (1.45, 0.8, 0.8, 2.1), strict=True):
        ce = F.cross_entropy(
            logits.flatten(0, -2),
            expected.flatten(),
            reduction="none",
            label_smoothing=0.001 if expected.ndim == 1 else 0,
        )
        if expected.ndim > 1:
            ce = ce * (1 + 1.1 * expected.flatten().gt(0))
        loss = loss + weight * ce.mean()
        correct &= logits.argmax(-1).eq(expected).reshape(len(rows), -1).all(-1)
    return loss, correct


def fit_voice(lines_by_act):
    grid = list(product(*PRESENTATION))
    lines = [lines_by_act[act][PRESENTATION[1].index(variant)] for act, variant in grid]
    size = max(map(len, lines)) + 1
    vocab = "\0" + "".join(sorted(set("".join(lines))))
    target = torch.tensor(
        [[vocab.index(c) for c in line] + [0] + [-100] * (size - len(line) - 1) for line in lines]
    )
    x = vector(grid, PRESENTATION)
    layer = Speller(PRESENTATION, size, vocab)
    opt = torch.optim.AdamW(layer.parameters(), lr=0.004)
    for _ in range(240):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(layer(x).flatten(0, 1), target.flatten())
        loss.backward()
        opt.step()
    layer.eval()
    with torch.inference_mode():
        if [layer.spell(k) for k in grid] != lines:
            raise RuntimeError("conditional voice did not recover all addresses")
    return layer, (size, vocab)


def train(name, seed, steps, size, rate, base, contrast=False, scope=False):
    if not (name.startswith("role_continuity_") and name.replace("_", "").isalnum()):
        raise ValueError(name)
    path = ROOT / "adapters" / (name + ".pt")
    result = ROOT / "results" / (name + "_train.json")
    if path.exists() or result.exists():
        raise FileExistsError(name)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    r = Random(seed)
    torch.manual_seed(seed)
    t = monotonic()
    if contrast:
        from .role_continuity_contrast import VOICE as lines
        from .role_continuity_contrast import sample as make
    else:
        make, lines = sample, REPLIES
    if scope:
        if not contrast:
            raise ValueError("--scope requires --contrast")
        from .role_continuity_scope import sample as make
    voice, dictionary = fit_voice(lines)
    if base.startswith("role_continuity_"):
        from .neural_dialogue import restore

        params = restore(base)
        if params["schema"] != SCHEMA:
            raise ValueError(base)
        model = Reader()
        model.load_state_dict(params["reader"])
    else:
        model = Reader.warm(base)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.009)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=rate / 10)
    stats = {
        "name": name,
        "parent": base,
        "parent_sha256": digest(path.with_name(base + ".pt")),
        "seed": seed,
        "steps": steps,
        "batch": size,
        "rate": rate,
        "log": [],
        "threads": torch.get_num_threads(),
        "device": "cpu",
        "params": sum(p.numel() for p in [*model.parameters(), *voice.parameters()]),
        "voice": {"steps": 240, "unique_lines": 12, "exact": 12},
        "sources": {
            k: digest(ROOT / (k + ".py"))
            for k in (
                "role_continuity_train",
                "role_continuity_lessons",
                "role_continuity_model",
                "role_goal_diverse",
                "role_goal_examples",
                "role_goal_model",
                "role_goal_plan",
            )
        },
    }
    stats["contrast"] = contrast
    if contrast:
        stats["sources"]["role_continuity_contrast"] = digest(ROOT / "role_continuity_contrast.py")
    stats["scope"] = scope
    if scope:
        stats["sources"]["role_continuity_scope"] = digest(ROOT / "role_continuity_scope.py")
    hits = total = 0
    for i in range(1, steps + 1):
        rows = [make(r) for _ in range(size)]
        opt.zero_grad(set_to_none=True)
        loss, exact = loss_for(model, rows)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.35, error_if_nonfinite=True)
        opt.step()
        sch.step()
        hits += int(exact.sum())
        total += size
        if i == 1 or i % 200 == 0 or i == steps:
            row = {
                "step": i,
                "seconds": round(monotonic() - t, 2),
                "loss": round(float(loss.detach()), 5),
                "exact": hits,
                "total": total,
            }
            print(row, flush=True)
            stats["log"].append(row)
            hits = total = 0
    tmp = path.with_suffix(".pending")
    with tmp.open("xb") as out:
        torch.save(
            {
                "schema": SCHEMA,
                "reader": model.state_dict(),
                "voice": voice.state_dict(),
                "dictionary": dictionary,
            },
            out,
        )
    tmp.rename(path)
    stats["sha256"] = digest(path)
    with result.open("x", encoding="utf8") as out:
        json.dump(stats, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="role_continuity_v1")
    p.add_argument("--base", default="n1_role_goal_general")
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--size", type=int, default=24)
    p.add_argument("--seed", type=int, default=73291)
    p.add_argument("--rate", type=float, default=0.00072)
    p.add_argument("--contrast", action="store_true")
    p.add_argument("--scope", action="store_true")
    train(**vars(p.parse_args()))
