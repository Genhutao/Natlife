"""Fit only a local scope voter on top of frozen scene and speech weights."""

import argparse
import json
import re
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
from .role_focus_scene import SCOPE_SCHEMA, SCOPES, ScopeReader
from .role_focus_scene_eval import held
from .role_focus_scope_data import sample
from .role_focus_scope_eval import evaluate, held_scope
from .verbatim import encode

PARENT = "n1_role_focus_k"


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
    r = Random(seed)
    blocked = {normalized(t) for t in [*old_held(), *holdout(), *held_frames(), *held(), *held_scope()]}
    net = ScopeReader()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0038, weight_decay=0.005)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0002)
    counts, seen = Counter(), set()
    for i in range(steps):
        texts, labels = [], []
        while len(texts) < batch:
            text, label = sample(r)
            key = normalized(text)
            if key in blocked or not 0 < len(text) <= MAX_TURN:
                continue
            texts.append(text)
            labels.append(SCOPES.index(label))
            counts[label] += 1
            seen.add(key)
        ids = encode(texts)
        ids[(torch.rand(ids.shape) < 0.025) & ids.ne(0)] = 1
        loss = F.cross_entropy(net(ids), torch.tensor(labels))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5, error_if_nonfinite=True)
        opt.step()
        decay.step()
        if i == 0 or (i + 1) % 400 == 0:
            print(i + 1, round(loss.item(), 4), flush=True)
    net.eval()
    results = evaluate(net)
    print(results["ok"], results["total"])
    for row in results["rows"]:
        if not row["ok"]:
            print(row)
    ck = restore(PARENT)
    ck.update(scope_schema=SCOPE_SCHEMA)
    ck["model"].update({"scope." + k: v for k, v in net.state_dict().items()})
    with path.open("xb") as f:
        torch.save(ck, f)
    if evaluate(RoleFocus.load(save).scope) != results:
        raise RuntimeError("scope reload mismatch")
    stats = dict(
        parent=PARENT,
        parent_sha256=digest(ROOT / "adapters" / (PARENT + ".pt")),
        seed=seed,
        steps=steps,
        batch=batch,
        threads=1,
        unique=len(seen),
        normalized_overlap=len(seen & blocked),
        samples=dict(counts),
        sha256=digest(path),
        results=results,
        params=sum(p.numel() for p in net.parameters()),
        code={p.name: digest(p) for p in sorted(ROOT.glob("role_focus*.py"))},
    )
    with report.open("x", encoding="utf8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", default=717812, type=int)
    parser.add_argument("--batch", default=44, type=int)
    parser.add_argument("--steps", default=1750, type=int)
    parser.add_argument("--save", required=True)
    run(**vars(parser.parse_args()))
