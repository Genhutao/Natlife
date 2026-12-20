"""Predict self/other, plan versus outcome, feeling, next move, and the evidence for each."""

import argparse
import json
import random
import time

import torch
from torch.nn import functional as F

from .action_lessons import OUTPUTS as LESSONS
from .action_lessons import batch
from .action_model import INPUTS, OUTPUTS, Agency
from .concept_train import ROOT
from .continual import digest


def train(steps=6500, resume=False):
    if OUTPUTS != LESSONS:
        raise ValueError("incompatible supervision")
    torch.set_num_threads(3)
    torch.manual_seed(52621)
    rng = random.Random(52621)
    m = Agency()
    opt = torch.optim.AdamW(m.parameters(), lr=0.0026, weight_decay=0.015)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.00017)
    path = ROOT / "adapters" / "n1_agency.pt"
    checkpoint = path.with_suffix(".resume")
    report = dict(
        parameters=sum(p.numel() for p in m.parameters()),
        seed=52621,
        steps=steps,
        episodes=steps * 56,
        ticks=0,
        log=[],
    )
    first = 1
    start = time.monotonic()
    if resume:
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if state["report"]["steps"] != steps:
            raise ValueError("step count changed")
        m.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        lr.load_state_dict(state["schedule"])
        rng.setstate(state["rng"])
        torch.set_rng_state(state["torch"])
        report = state["report"]
        first = report["log"][-1]["step"] + 1
        start -= report["log"][-1]["elapsed"]
    for step in range(first, steps + 1):
        length = rng.choice((10, 12, 14, 16, 16, 18, 20, 24))
        x, y, origins = batch(rng, 56, length)
        report["ticks"] += 56 * length
        predicted = m(x)
        loss = sum(
            F.cross_entropy(v.flatten(0, 1), t.flatten())
            for v, t in zip(predicted.answers, y.unbind(-1), strict=True)
        )
        pointer = F.cross_entropy(predicted.evidence.flatten(0, 2), origins.flatten() + 1)
        balance = predicted.mix.mean((0, 1)).square().sum()
        loss = loss + 2.1 * pointer + 0.03 * balance
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        lr.step()
        if step == 1 or step % 250 == 0 or step == steps:
            with torch.no_grad():
                success = (predicted.choices() == y).all(-1)
                sources = predicted.evidence.argmax(-1) == origins + 1
                row = dict(
                    step=step,
                    loss=round(float(loss.detach()), 5),
                    correct=int(success.sum()),
                    length=length,
                    exact=int(success.all(1).sum()),
                    sources=round(float(sources.float().mean()), 4),
                    elapsed=round(time.monotonic() - start, 1),
                )
            report["log"].append(row)
            print(row, flush=True)
            if step % 500 == 0:
                temp = path.with_suffix(".pending")
                torch.save(
                    dict(
                        model=m.state_dict(),
                        report=report,
                        opt=opt.state_dict(),
                        schedule=lr.state_dict(),
                        rng=rng.getstate(),
                        torch=torch.get_rng_state(),
                    ),
                    temp,
                )
                temp.replace(checkpoint)
    temp = path.with_suffix(".trained")
    torch.save(dict(model=m.state_dict(), inputs=INPUTS, outputs=OUTPUTS), temp)
    temp.replace(path)
    report["sha256"] = digest(path)
    (ROOT / "results" / ("train_" + path.stem + ".json")).write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--resume", action="store_true")
    train(**vars(p.parse_args()))
