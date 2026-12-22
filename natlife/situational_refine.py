"""Retain short ordinary utterances while learning multi-clause and quoted boundaries."""

import argparse
import json
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .situational_augment import varied
from .situational_net import SCHEMA, SituationNet
from .situational_train import batch, bindings


def train(name, base, seed, steps, size, rate):
    if not name.startswith("n1_situational") or not name.replace("_", "").isalnum():
        raise ValueError(name)
    out = ROOT / "adapters" / f"{name}.pt"
    report = ROOT / "results" / f"train_{name}.json"
    if out.exists() or report.exists():
        raise FileExistsError(name)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    r = Random(seed)
    network = SituationNet.load(base).train()
    network.emb.requires_grad_(False)
    params = [p for p in network.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=rate, weight_decay=0.007)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=rate * 0.1)
    stats = dict(
        seed=seed,
        steps=steps,
        batch=size,
        lr=rate,
        source={
            x: digest(ROOT / x)
            for x in (
                "situational_net.py",
                "situational_lessons.py",
                "situational_train.py",
                "situational_augment.py",
                "situational_refine.py",
                "quantity_net.py",
                "verbatim.py",
            )
        },
        parent=digest(ROOT / "adapters" / f"{base}.pt"),
        trainable=sum(p.numel() for p in params),
        total=sum(p.numel() for p in network.parameters()),
        train=[],
        scope="Synthetic multi-clause generalization fit. Metrics are minibatch diagnostics.",
    )
    start = monotonic()
    ok = total = 0
    for step in range(1, steps + 1):
        x, (act, ref, spans) = batch([varied(r) for _ in range(size)])
        routes, options, goal = bindings(r, size)
        a, b, p = network(x)
        pred = network.score(routes, options)
        loss = (
            F.cross_entropy(a, act, label_smoothing=0.009)
            + F.cross_entropy(b, ref, label_smoothing=0.009)
            + 0.6 * F.cross_entropy(pred, goal)
        )
        ptr = F.cross_entropy(p.flatten(0, 1), spans.flatten(), reduction="none")
        loss = loss + (ptr * torch.where(spans.flatten().eq(0), 0.8, 2.5)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.3, error_if_nonfinite=True)
        opt.step()
        sch.step()
        ok += int(((a.argmax(-1) == act) & (b.argmax(-1) == ref) & (p.argmax(-1) == spans).all(1)).sum())
        total += len(act)
        if step % 200 == 0 or step in (1, steps):
            row = dict(
                step=step,
                elapsed=round(monotonic() - start, 2),
                exact=round(ok / total, 5),
                loss=round(float(loss.detach()), 5),
            )
            print(row, flush=True)
            stats["train"].append(row)
            ok = total = 0
    torch.save(dict(schema=SCHEMA, model=network.eval().state_dict()), out)
    stats["sha256"] = digest(out)
    report.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="n1_situational_varied")
    p.add_argument("--base", default="n1_situational")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--size", type=int, default=34)
    p.add_argument("--seed", type=int, default=827061)
    p.add_argument("--rate", type=float, default=0.00108)
    train(**vars(p.parse_args()))
