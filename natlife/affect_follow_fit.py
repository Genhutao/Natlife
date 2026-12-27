"""Optimize a short reply reader and an extractive source pointer on one CPU."""

import argparse
import json
import re
from collections import Counter
from random import Random

import torch
from torch.nn import functional as F

from .affect_follow import FORMAT, LIMIT, MOVES, REPORTS, Reader, batch
from .affect_follow_data import broader, event, source
from .affect_follow_eval import evaluate, excluded, key
from .affect_follow_transfer import REPHRASE
from .concept_train import ROOT
from .continual import digest


def ban(expanded):
    return excluded() | ({key(t) for t, _ in REPHRASE} if expanded else set())


def rows(r, n, deny, expanded=False):
    result = []
    while len(result) < n:
        if len(result) < n * 2 // 3:
            text, label = broader(r) if expanded else event(r)
            span = ()
        else:
            text, label, span = source(r)
        if (
            not 0 < len(text) <= LIMIT
            or key(text) in deny
            or span
            and key(text[span[0] : span[1] + 1]) in deny
        ):
            continue
        result.append((text, label, span))
    return result


def train(seed, steps, width, save, expanded):
    if not re.fullmatch(r"n1_affect_follow_[a-z0-9]+", save):
        raise ValueError(save)
    report = ROOT / "results" / ("train_" + save + ".json")
    path = ROOT / "adapters" / (save + ".pt")
    if report.exists() or path.exists():
        raise FileExistsError(save)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    r = Random(seed)
    torch.manual_seed(seed)
    net = Reader()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0034, weight_decay=0.005)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00016)
    counts, seen, deny = Counter(), set(), ban(expanded)
    for i in range(steps):
        samples = rows(r, width, deny, expanded)
        n = width * 2 // 3
        for text, label, span in samples:
            counts[label] += 1
            seen.add(key(text))
        ids = batch([s[0] for s in samples])
        ids[(torch.rand(ids.shape) < 0.023) & ids.ne(0)] = 1
        a, b, c = net(ids)
        actions = torch.tensor([MOVES.index(s[1]) for s in samples[:n]])
        cases = torch.tensor([REPORTS.index(s[1]) for s in samples[n:]])
        pointers = torch.tensor([s[2] or (-100, -100) for s in samples[n:]])
        loss = F.cross_entropy(a[:n], actions) + 0.6 * F.cross_entropy(b[n:], cases)
        if pointers.ge(0).any():
            loss += 0.5 * F.cross_entropy(c[n:], pointers, ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5, error_if_nonfinite=True)
        opt.step()
        decay.step()
        if i == 0 or (i + 1) % 400 == 0:
            print(i + 1, round(loss.item(), 4), flush=True)
    net.eval()
    result = evaluate(net)
    print(result["ok"], result["total"], result["counts"])
    for row in result["rows"]:
        if not row["ok"]:
            print(row)
    with path.open("xb") as stream:
        torch.save(dict(format=FORMAT, model=net.state_dict()), stream)
    if evaluate(Reader.load(save)) != result:
        raise RuntimeError("follow-up reader reload mismatch")
    stats = dict(
        samples=dict(counts),
        seed=seed,
        batch=width,
        steps=steps,
        threads=1,
        expanded=expanded,
        unique=len(seen),
        normalized_overlap=sorted(seen & deny),
        sha256=digest(path),
        results=result,
        params=sum(p.numel() for p in net.parameters()),
        code={p.name: digest(p) for p in sorted(ROOT.glob("affect_follow*.py"))},
    )
    with report.open("x", encoding="utf8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=118421)
    p.add_argument("--steps", type=int, default=1800)
    p.add_argument("--width", type=int, default=42)
    p.add_argument("--expanded", action="store_true")
    p.add_argument("--save", required=True)
    train(**vars(p.parse_args()))
