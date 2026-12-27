"""Fit only a small address encoder, leaving every existing role and voice weight frozen."""

import argparse
import json
import re
import time
from collections import Counter
from random import Random

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .neural_dialogue import restore
from .role_description_eval import held as old_held
from .role_description_fit import normalized
from .role_entry import MAX_TURN
from .role_focus import ADAPTER, RoleFocus
from .role_focus_eval import holdout
from .role_focus_frame_eval import held_frames
from .role_focus_scene import MOVES, SCENE_SCHEMA, SIZES, SceneReader
from .role_focus_scene_data import sample
from .role_focus_scene_eval import evaluate, held
from .verbatim import encode

PARENT = "n1_role_focus_h"


def run(seed, steps, batch, save):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not re.fullmatch(ADAPTER + r"(?:_[a-z0-9]+)*", save):
        raise ValueError(save)
    path = ROOT / "adapters" / (save + ".pt")
    report = ROOT / "results" / ("train_" + save + ".json")
    if path.exists() or report.exists():
        raise FileExistsError(save)
    torch.manual_seed(seed)
    rng = Random(seed)
    banned = {normalized(t) for t in [*held(), *held_frames(), *old_held(), *holdout()]}
    net = SceneReader()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0035, weight_decay=0.004)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00015)
    seen, counts = set(), Counter()
    start = time.monotonic()
    for i in range(steps):
        rows = []
        while len(rows) < batch:
            row = sample(rng)
            key = normalized(row.text)
            if key in banned or not 0 < len(row.text) <= MAX_TURN:
                continue
            seen.add(key)
            counts[row.move] += 1
            rows.append(row)
        ids = encode([r.text for r in rows])
        ids[(torch.rand(ids.shape) < 0.032) & ids.ne(0)] = 1
        valid = ids.ne(0)
        y = torch.tensor([MOVES.index(r.move) for r in rows])
        sizes = torch.tensor([SIZES.index(r.size) for r in rows])
        slots = torch.tensor([list(r.labels) + [0] * (ids.size(1) - len(r.labels)) for r in rows])
        voices = torch.tensor([list(r.voices) + [0] * (ids.size(1) - len(r.voices)) for r in rows])
        act, scale, tags, views = net(ids)
        loss = F.cross_entropy(act, y)
        for logits, target, factor in ((tags, slots, 1.0), (views, voices, 0.6)):
            mask = valid * (0.045 + 0.955 * target.ne(0))
            loss += (
                factor
                * (F.cross_entropy(logits.transpose(1, 2), target, reduction="none") * mask).sum()
                / mask.sum()
            )
        weights = torch.tensor([0.1, 1.0, 1.0])
        loss += 0.35 * F.cross_entropy(scale, sizes, weight=weights)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if i == 0 or (i + 1) % 300 == 0:
            print(i + 1, round(loss.item(), 4), round(time.monotonic() - start, 2), flush=True)
    net.eval()
    results = evaluate(net)
    print(results["counts"], flush=True)
    for row in results["rows"]:
        if not row["ok"]:
            print(row, flush=True)
    stats = {
        "seed": seed,
        "steps": steps,
        "batch": batch,
        "threads": 1,
        "unique": len(seen),
        "normalized_overlap": len(seen & banned),
        "samples": dict(counts),
        "parent": PARENT,
        "parent_sha256": digest(ROOT / "adapters" / (PARENT + ".pt")),
        "code": {p.name: digest(p) for p in sorted(ROOT.glob("role_focus*.py"))},
        "params": sum(p.numel() for p in net.parameters()),
        "results": results,
    }
    ck = restore(PARENT)
    ck.update(scene_schema=SCENE_SCHEMA)
    ck["model"].update({"address." + k: v for k, v in net.state_dict().items()})
    with path.open("xb") as f:
        torch.save(ck, f)
    stats["sha256"] = digest(path)
    if evaluate(RoleFocus.load(save).address) != results:
        raise RuntimeError("scene reload mismatch")
    with report.open("x", encoding="utf8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=90171)
    p.add_argument("--steps", type=int, default=1800)
    p.add_argument("--batch", type=int, default=44)
    p.add_argument("--save", required=True)
    run(**vars(p.parse_args()))
