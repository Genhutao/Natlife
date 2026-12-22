"""Train the single-message experience parser. Synthetic speech only."""

import argparse
import json
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .outcome_course import sample
from .outcome_language import SCHEMA, Reader
from .verbatim import encode


def train(name, steps, seed, batch_size, rate, *, base=None, course=sample, extra=()):
    if not name.startswith("n1_outcome") or not name.replace("_", "").isalnum():
        raise ValueError(name)
    out = ROOT / "adapters" / (name + ".pt")
    result = ROOT / "results" / ("train_" + name + ".json")
    if out.exists() or result.exists():
        raise FileExistsError(name)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    net = Reader.load(base).train() if base else Reader.warm()
    net.emb.requires_grad_(False)
    params = [p for p in net.parameters() if p.requires_grad]
    stats = dict(
        steps=steps,
        seed=seed,
        batch=batch_size,
        rate=rate,
        params=sum(p.numel() for p in params),
        total=sum(p.numel() for p in net.parameters()),
        parent=digest(ROOT / "adapters" / ((base or "n1_sprout_clues") + ".pt")),
        source={
            f: digest(ROOT / f)
            for f in (
                "outcome_language.py",
                "outcome_course.py",
                "outcome_train.py",
                "situational_lessons.py",
                "studio.py",
                "quantity_net.py",
                "verbatim.py",
                *extra,
            )
        },
        diagnostics=[],
        scope="Online accuracy on synthetic training batches, includes negatives. Measure new contexts, phrases and complete histories separately.",
    )
    opt = torch.optim.AdamW(params, lr=rate, weight_decay=0.007)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00009)
    rng = Random(seed)
    start = monotonic()
    total = exact = sense = 0
    for step in range(1, steps + 1):
        rows = [course(rng) for _ in range(batch_size)]
        labels = [torch.tensor(g) for g in zip(*(r.labels() for r in rows), strict=True)]
        *roles, spans = net(encode([r.text for r in rows]))
        heads = labels[:-1]
        loss = sum(
            F.cross_entropy(o, v, label_smoothing=0.005) for o, v in zip(roles, heads, strict=True)
        )
        target = labels[-1].flatten()
        per = F.cross_entropy(spans.flatten(0, 1), target, reduction="none")
        loss = loss + (per * torch.where(target == 0, 0.45, 3.4)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.5, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        matched = torch.stack([o.argmax(-1) == v for o, v in zip(roles, heads, strict=True)]).all(0)
        total += len(rows)
        sense += int(matched.sum())
        exact += int((matched & (spans.argmax(-1) == labels[-1]).all(1)).sum())
        if step % 250 == 0 or step in (1, steps):
            rec = dict(
                step=step,
                roles=round(sense / total, 5),
                whole=round(exact / total, 5),
                elapsed=round(monotonic() - start, 1),
                loss=round(float(loss.detach()), 5),
            )
            stats["diagnostics"].append(rec)
            print(rec, flush=True)
            total = exact = sense = 0
    torch.save(dict(schema=SCHEMA, model=net.eval().state_dict()), out)
    stats["sha256"] = digest(out)
    result.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="n1_outcome")
    p.add_argument("--seed", type=int, default=919281)
    p.add_argument("--steps", type=int, default=4600)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--rate", type=float, default=0.00185)
    train(**vars(p.parse_args()))
