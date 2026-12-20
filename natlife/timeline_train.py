"""N1 multi-task learning for event classification, calendar grounding and verbatim slots."""

import argparse
import json
import random
import time
from dataclasses import asdict

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .timeline import CONFIG, TimelineN1, batch_text, symbols
from .timeline_data import example, unrelated
from .timeline_variation import variation


def targets(samples, width):
    result = torch.zeros(len(samples), width, 2)
    for i, s in enumerate(samples):
        for j, field in enumerate((s.item, s.cue)):
            if field:
                pos = s.text.rindex(field)
                x = len(list(symbols(s.text[:pos]))) + 1
                result[i, x : x + len(list(symbols(field))), j] = 1
    return result


def train(steps=4800, seed=1409, extend=False):
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    rng = random.Random(seed)
    model = TimelineN1()
    parent = ROOT / "adapters" / "n1_timeline.pt"
    if extend:
        model.load_state_dict(torch.load(parent, map_location="cpu", weights_only=True)["model"])
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=0.00125 if extend else 0.002
    )
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.00032)
    path = ROOT / "adapters" / "n1_calendar.pt" if extend else parent
    report = dict(
        steps=steps,
        seed=seed,
        rows=64 * steps,
        parameters=sum(p.numel() for p in model.parameters()),
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        log=[],
    )
    if extend:
        report["parent_sha256"] = digest(parent)
    start = time.perf_counter()
    for step in range(1, steps + 1):
        samples = [
            unrelated(rng)
            if rng.random() < 0.04
            else variation(rng)
            if extend and rng.random() < 0.67
            else example(rng)
            for _ in range(64)
        ]
        ids, lengths = batch_text([s.text for s in samples])
        labels = targets(samples, ids.size(1))
        replace = (labels.sum(-1) > 0) & (torch.rand(ids.shape) < 0.44)
        ids = torch.where(replace, torch.randint(264, 21256, ids.shape), ids)
        event, aux = model(ids, lengths)
        fields = torch.tensor([s.field for s in samples])
        times = torch.tensor([s.age for s in samples])
        flags = torch.tensor([s.flags for s in samples], dtype=torch.float32)
        valid = ids >= 8
        loss = F.cross_entropy(event.slot, fields) + F.cross_entropy(event.age, times)
        loss = loss + 3 * F.binary_cross_entropy_with_logits(event.flags, flags)
        loss = loss + 3 * F.binary_cross_entropy_with_logits(
            event.spans[valid], labels[valid], pos_weight=torch.tensor([5.0, 6.0])
        )
        loss = loss + 0.003 * aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        lr.step()
        if step == 1 or step % 100 == 0 or step == steps:
            ok = (
                ((fields < 0) | (fields == event.slot.argmax(-1)))
                & ((times < 0) | (times == event.age.argmax(-1)))
                & ((event.flags > 0) == flags).all(1)
                & ((event.spans > 0) == labels).flatten(1).all(1)
            )
            row = dict(
                step=step,
                loss=round(loss.item(), 5),
                exact=int(ok.sum()),
                elapsed=round(time.perf_counter() - start, 1),
            )
            report["log"].append(row)
            print(row, flush=True)
        if step % 1200 == 0 or step == steps:
            dest = path if step == steps else path.with_suffix(f".step{step}.pt")
            torch.save(
                dict(config=asdict(CONFIG), model=model.state_dict(), steps=step, seed=seed), dest
            )
    report["sha256"] = digest(path)
    (ROOT / "results" / f"train_{path.stem}.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4800)
    ap.add_argument("--extend", action="store_true")
    opts = ap.parse_args()
    train(opts.steps, 1867 if opts.extend else 1409, opts.extend)
