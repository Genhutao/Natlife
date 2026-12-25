"""Fit the temporal update on counterfactual streams, separately from perception."""

import argparse

import torch
from torch.nn import functional as F

from .native_pattern import Evidence, exercise
from .native_plastic import pack, unpack
from .native_trace import EOS, STEPS
from .native_trace_fit import REPORT, ROOT, STORE, base, digest, write_report
from .visit_course import UNCERTAIN


def train(tag, steps=1900, seed=48714):
    if not tag.isalnum() or steps < 1:
        raise ValueError("invalid run")
    target = STORE / ("pattern_gate_" + tag + ".pt")
    report = REPORT / ("pattern_gate_" + tag + ".json")
    if target.exists() or report.exists():
        raise FileExistsError(tag)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed + 41)
    tok, frame, _ = base()
    ids = tok.encode(UNCERTAIN, allow_special=False) + [EOS]
    if len(ids) > STEPS:
        raise ValueError("uncertainty supervision too long")
    empty = unpack(pack(frame.vectors[torch.tensor(ids + [0] * (STEPS - len(ids)))]))
    model = Evidence()
    opt = torch.optim.AdamW(model.parameters(), lr=0.016, weight_decay=0.0004)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0015)
    logs = []
    for i in range(1, steps + 1):
        data, elapsed, labels = exercise(g)
        scores = model.trajectory(data, elapsed)
        loss = (
            F.binary_cross_entropy_with_logits(scores, labels)
            + 0.12 * (model.empty - empty).square().sum()
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if i == 1 or i % 250 == 0 or i == steps:
            hits = (scores.detach().gt(0) == labels.bool()).float().mean((0, 1))
            item = dict(step=i, loss=round(float(loss.detach()), 6), agreement=hits.tolist())
            logs.append(item)
            print(item, flush=True)
    with torch.no_grad():
        unseen = torch.Generator().manual_seed(seed + 6508)
        x, t, y = exercise(unseen, batch=512, steps=11)
        acc = (model.trajectory(x, t).gt(0) == y.bool()).float().mean((0, 1))
    meta = dict(
        seed=seed,
        steps=steps,
        width=96,
        length=8,
        parameters=sum(p.numel() for p in model.parameters()),
        sources={
            f: digest(ROOT / f)
            for f in (
                "native_pattern.py",
                "native_pattern_gate.py",
                "native_plastic.py",
                "native_trace.py",
                "visit_course.py",
            )
        },
        stream_agreement=acc.tolist(),
        logs=logs,
        scope="Synthetic recurrence supervision, independently sampled streams of length 11. Days are simulated; score thresholds are learned from a chosen retention target. This is not text generation accuracy.",
    )
    with target.open("xb") as f:
        torch.save(dict(info=meta, state=model.state_dict()), f)
    write_report(report, dict(meta, sha256=digest(target)))
    print("done", tag, acc.tolist(), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--tag", required=True)
    cli.add_argument("--steps", type=int, default=1900)
    cli.add_argument("--seed", type=int, default=48714)
    train(**vars(cli.parse_args()))
