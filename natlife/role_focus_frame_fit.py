"""Freeze the role head and learn only prop relations and a continuation reader."""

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
from .role_description_eval import held
from .role_description_fit import normalized
from .role_entry import MAX_TURN
from .role_focus import ADAPTER, RoleFocus
from .role_focus_eval import evaluate as role_scores
from .role_focus_eval import holdout, regression
from .role_focus_frame import DIRECTIONS, FRAME_SCHEMA, REQUESTS, FrameHeads
from .role_focus_frame_data import request, scene
from .role_focus_frame_eval import evaluate, held_frames
from .role_focus_transfer import CONTROL, challenges
from .verbatim import encode

PARENT = "n1_role_focus_c"


def run(seed, steps, batch, save):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    if save:
        if not re.fullmatch(ADAPTER + r"(?:_[a-z0-9]+)*", save):
            raise ValueError(save)
        path = ROOT / "adapters" / (save + ".pt")
        report = ROOT / "results" / ("train_" + save + ".json")
        if path.exists() or report.exists():
            raise FileExistsError(save)
    model = RoleFocus.load(PARENT)
    model.frame = FrameHeads()
    r = Random(seed)
    texts = [
        *held(),
        *holdout(),
        *held_frames(),
        *(x[1] for x in challenges()),
        *(x[0] for x in CONTROL),
    ]
    banned = {normalized(s) for s in texts}
    seen, counts = set(), Counter()
    net = model.frame.train()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.008)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.0001)
    start = time.monotonic()
    for step in range(steps):
        rows = []
        while len(rows) < batch:
            row = scene(r) if len(rows) < batch // 2 else request(r)
            key = normalized(row.text)
            if key in banned or len(row.text) > MAX_TURN:
                continue
            counts[row.intent or row.direction] += 1
            seen.add(key)
            rows.append(row)
        ids = encode([row.text for row in rows])
        width = ids.size(1)
        ids[(torch.rand(ids.shape) < 0.035) & ids.ne(0)] = 1
        roles = torch.tensor([list(row.slots) + [0] * (width - len(row.slots)) for row in rows])
        phase = torch.tensor([int(row.offered) for row in rows])
        n = batch // 2
        verbs = torch.tensor([row.action for row in rows[:n]])
        dirs = torch.tensor([DIRECTIONS.index(row.direction) for row in rows[:n]])
        edible = torch.tensor([int(row.food) for row in rows[:n]])
        acts = torch.tensor([REQUESTS.index(row.intent) for row in rows[n:]])
        relation, food, predicates, scores = net(ids, roles, phase)
        loss = F.cross_entropy(relation[:n], dirs) + 0.75 * F.cross_entropy(predicates[:n], verbs)
        loss += 1.35 * F.cross_entropy(food[:n], edible) + 1.25 * F.cross_entropy(scores[n:], acts)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step == 0 or (step + 1) % 300 == 0 or step == steps - 1:
            print(step + 1, round(loss.item(), 4), round(time.monotonic() - start, 2), flush=True)
    model.eval()
    results = evaluate(model)
    stats = {
        "parent": PARENT,
        "parent_sha256": digest(ROOT / "adapters" / (PARENT + ".pt")),
        "seed": seed,
        "batch": batch,
        "steps": steps,
        "threads": 1,
        "counts": dict(counts),
        "unique": len(seen),
        "normalized_overlap": len(seen & banned),
        "frame": results,
        "code": {p.name: digest(p) for p in sorted(ROOT.glob("role_focus*.py"))},
        "params": sum(p.numel() for p in net.parameters()),
        "role": role_scores(model),
        "legacy": regression(model),
    }
    print(results["counts"], stats["role"]["counts"], stats["legacy"]["counts"], flush=True)
    print("first", results["rows"][0], flush=True)
    for test in results["rows"]:
        if not test["ok"]:
            print(test, flush=True)
    if save:
        ck = restore(PARENT)
        ck.update(frame_schema=FRAME_SCHEMA, model=model.state_dict())
        with path.open("xb") as out:
            torch.save(ck, out)
        stats["sha256"] = digest(path)
        restored = RoleFocus.load(save)
        if evaluate(restored) != results or role_scores(restored) != stats["role"]:
            raise RuntimeError("frame reload mismatch")
        with report.open("x", encoding="utf-8") as out:
            json.dump(stats, out, indent=2, ensure_ascii=False)
            out.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=71104)
    parser.add_argument("--steps", type=int, default=1650)
    parser.add_argument("--batch", type=int, default=56)
    parser.add_argument("--save", default="")
    run(**vars(parser.parse_args()))
