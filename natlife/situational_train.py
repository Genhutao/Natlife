"""Train current-event span pointers and a memory address scorer on disjoint inputs."""

import argparse
import json
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .situational_lessons import comparison, sample
from .situational_net import ROUTES, SCHEMA, SituationNet
from .verbatim import encode


def batch(examples):
    x = encode([row.text for row in examples])
    y = [torch.tensor(t) for t in zip(*(row.labels() for row in examples), strict=True)]
    return x, y


def bindings(r, n):
    ref, memory, target = [torch.tensor(t) for t in zip(*(comparison(r) for _ in range(n)), strict=True)]
    routes = F.one_hot(ref, len(ROUTES)).float()
    return routes, memory, target


def train(name, steps, seed, batch_size, rate):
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
    network = SituationNet.warm()
    network.train()
    network.emb.requires_grad_(False)
    params = [p for p in network.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=rate, weight_decay=0.007)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=rate * 0.075)
    stats = dict(
        seed=seed,
        steps=steps,
        batch=batch_size,
        lr=rate,
        source={
            x: digest(ROOT / x)
            for x in (
                "situational_net.py",
                "situational_lessons.py",
                "situational_train.py",
                "quantity_net.py",
                "verbatim.py",
            )
        },
        parent=digest(ROOT / "adapters" / "n1_sprout_clues.pt"),
        trainable=sum(p.numel() for p in params),
        total=sum(p.numel() for p in network.parameters()),
        train=[],
        scope="Online fit diagnostics only. No private conversations, web data or evaluation prompts.",
    )
    start = monotonic()
    ok = total = bound = 0
    for step in range(1, steps + 1):
        x, (act, ref, spans) = batch([sample(r) for _ in range(batch_size)])
        route, options, goal = bindings(r, batch_size)
        a, b, p = network(x)
        binding = network.score(route, options)
        loss = (
            F.cross_entropy(a, act, label_smoothing=0.008)
            + F.cross_entropy(b, ref, label_smoothing=0.008)
            + 0.8 * F.cross_entropy(binding, goal)
        )
        pointers = F.cross_entropy(p.flatten(0, 1), spans.flatten(), reduction="none")
        loss = loss + (pointers * torch.where(spans.flatten().eq(0), 0.65, 2.25)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.6, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        ok += int(((a.argmax(-1) == act) & (b.argmax(-1) == ref) & (p.argmax(-1) == spans).all(1)).sum())
        bound += int((binding.argmax(-1) == goal).sum())
        total += len(act)
        if step % 200 == 0 or step in (1, steps):
            entry = dict(
                step=step,
                exact=round(ok / total, 5),
                bound=round(bound / total, 5),
                elapsed=round(monotonic() - start, 2),
                loss=round(float(loss.detach()), 5),
            )
            print(entry, flush=True)
            stats["train"].append(entry)
            ok = bound = total = 0
    torch.save(dict(schema=SCHEMA, model=network.eval().state_dict()), out)
    stats["sha256"] = digest(out)
    report.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="n1_situational")
    p.add_argument("--steps", type=int, default=3800)
    p.add_argument("--seed", type=int, default=792416)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--rate", type=float, default=0.00188)
    train(**vars(p.parse_args()))
