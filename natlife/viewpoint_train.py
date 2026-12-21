"""Distinguish co-occurring role changes, identifier writes, attribution questions and scope."""

import argparse
import json
import time
from random import Random

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .dialogue_state import MAX_NAME
from .timeline import batch_text, symbols
from .viewpoint import CLEAR, DIRECTION, SUBJECT, PointOfView
from .viewpoint_data import sample


def batch(rows):
    ids, lengths = batch_text([x.text for x in rows])
    if lengths.max() > 96:
        raise ValueError("too long")
    tags = torch.zeros(len(rows), 3, ids.size(1))
    for i, row in enumerate(rows):
        for j, name in enumerate(row.names):
            if not name:
                continue
            start = 1 + len(list(symbols(row.text[: row.text.index(name)])))
            size = len(list(symbols(name)))
            if size > MAX_NAME:
                raise ValueError(name)
            tags[i, j, start : start + size] = 1.0
    labels = [
        torch.tensor([bank.index(getattr(r, field)) for r in rows])
        for bank, field in (
            (DIRECTION, "direction"),
            (SUBJECT, "query"),
            (CLEAR, "wipe"),
            ((False, True), "short"),
        )
    ]
    return ids, lengths, labels, tags


def train(steps=8200, threads=2, nuance=False, discourse=False):
    if discourse:
        nuance = True
    source = sample
    name = "n1_viewpoint"
    if nuance:
        from .nuance_data import nuanced

        source = nuanced
        name = "n1_nuance"
    if discourse:
        from .discourse_data import scene

        source = scene
        name = "n1_discourse"
    torch.set_num_threads(threads)
    seed = 665144
    torch.manual_seed(seed)
    rng = Random(seed)
    net = PointOfView()
    parent = ROOT / ("adapters/n1_viewpoint.pt" if nuance else "adapters/n1_props.pt")
    if discourse:
        parent = ROOT / "adapters/n1_nuance.pt"
    if nuance:
        expected = json.loads((ROOT / f"results/train_{parent.stem}.json").read_text(encoding="utf8"))
        if digest(parent) != expected["sha256"]:
            raise ValueError("unexpected parent")
    state = torch.load(parent, map_location="cpu", weights_only=True)["model"]
    keys = net.state_dict()
    net.load_state_dict(
        {k: v for k, v in state.items() if k in keys and keys[k].shape == v.shape}, strict=False
    )
    main = [p for layer in (net.reduce, net.attend, net.address, net.read) for p in layer.parameters()]
    backbone = [p for p in net.parameters() if p.requires_grad and all(p is not a for a in main)]
    opt = torch.optim.AdamW(
        [dict(params=backbone, lr=0.00046), dict(params=main, lr=0.0013)], weight_decay=0.012
    )
    if nuance:
        for group in opt.param_groups:
            group["lr"] *= 0.58
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000066)
    report = dict(
        steps=steps,
        seed=seed,
        parent=digest(parent),
        parameters=sum(p.numel() for p in net.parameters()),
        data=digest(ROOT / "viewpoint_data.py"),
        log=[],
    )
    if nuance:
        report["nuance"] = digest(ROOT / "nuance_data.py")
    if discourse:
        report["discourse"] = digest(ROOT / "discourse_data.py")
    start = time.monotonic()
    for i in range(1, steps + 1):
        rows = [source(rng) for j in range(32)]
        ids, lengths, labels, tags = batch(rows)
        corrupt = (ids >= 8) & (torch.rand(ids.shape) < 0.048) & (tags.sum(1) == 0)
        ids.masked_fill_(corrupt, 3)
        *pred, flags, scores, aux = net(ids, lengths)
        present = tags.sum(-1) > 0
        mask = (ids >= 8)[:, None, :].expand_as(tags)
        point = F.binary_cross_entropy_with_logits(
            scores[mask], tags[mask], pos_weight=tags.new_tensor(7.5)
        )
        loss = (
            1.3 * point + 0.003 * aux + 0.8 * F.binary_cross_entropy_with_logits(flags, present.float())
        )
        if present.any():
            interval = (
                F.pad(scores, (0, MAX_NAME - 1), value=-100).unfold(2, MAX_NAME, 1).cumsum(-1).flatten(2)
            )
            index = tags.argmax(-1) * MAX_NAME + tags.sum(-1).long() - 1
            loss = loss + 0.16 * F.cross_entropy(interval[present], index[present])
        for p, y in zip(pred, labels, strict=True):
            loss = loss + F.cross_entropy(p, y, label_smoothing=0.025)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        if i == 1 or i % 250 == 0 or i == steps:
            accuracy = [int((p.argmax(1) == y).sum()) for p, y in zip(pred, labels, strict=True)]
            row = dict(
                step=i,
                loss=round(float(loss.detach()), 4),
                elapsed=round(time.monotonic() - start, 1),
                accuracy=accuracy,
                exact=int(((scores > 0) == tags.bool()).all(-1).all(-1).sum()),
            )
            report["log"].append(row)
            print(row, flush=True)
    path = ROOT / f"adapters/{name}.pt"
    tmp = path.with_suffix(".temp")
    torch.save(dict(model=net.state_dict(), labels=(DIRECTION, SUBJECT, CLEAR)), tmp)
    tmp.replace(path)
    report["sha256"] = digest(path)
    (ROOT / f"results/train_{name}.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=8200)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--nuance", action="store_true")
    p.add_argument("--discourse", action="store_true")
    train(**vars(p.parse_args()))
