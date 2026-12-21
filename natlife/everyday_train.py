"""Rehearse disjoint domains and the old reader while learning dialogue ellipsis."""

import argparse
import json
import time
from random import Random

import torch

from .anchor_train import exercises, objectives
from .concept_train import ROOT
from .continual import digest
from .everyday_lessons import sample
from .everyday_model import ConversationalReader
from .exchange_model import FORMS
from .exchange_train import samples as older
from .fact_exercises import Exercise
from .fact_model import LENGTH, OUTCOMES
from .felt_lessons import sample as response
from .neural_dialogue import restore


def curriculum(rng, size):
    p = rng.random()
    if p < 0.31:
        return older(rng, size)
    if p < 0.47:
        return exercises(rng, size)
    rows = [sample(rng) for i in range(size)]
    if p > 0.915:
        # Declarative last turn and non-factual dialogue are negative controls.
        rows = [
            Exercise(
                "ordinary",
                r.turns,
                response(rng).text if rng.random() < 0.45 else sample(rng).turns[0],
                (),
            )
            for r in rows
        ]
    return rows, False


def train(steps=47600, threads=2, resume=False):
    seed = 269309
    rng = Random(seed)
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    old = restore("n1_relay")
    net = ConversationalReader(old["d"])
    pending = net.load_state_dict(old["model"], strict=False)
    if pending.unexpected_keys or not all(x.startswith("focus_") for x in pending.missing_keys):
        raise ValueError("incompatible parent")
    fresh = [p for key, p in net.named_parameters() if key in pending.missing_keys]
    base = [p for key, p in net.named_parameters() if key not in pending.missing_keys]
    opt = torch.optim.AdamW(
        [dict(params=fresh, lr=0.0011), dict(params=base, lr=0.00032)], weight_decay=0.009
    )
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00004)
    meta = dict(
        steps=steps,
        batch=12,
        seed=seed,
        threads=threads,
        parameters=sum(p.numel() for p in net.parameters()),
        fresh=sum(p.numel() for p in fresh),
        source={
            name: digest(ROOT / (name + ".py"))
            for name in (
                "everyday_lessons",
                "everyday_model",
                "everyday_train",
                "felt_lessons",
                "exchange_train",
                "anchor_train",
            )
        },
        parent=digest(ROOT / "adapters/n1_relay.pt"),
        log=[],
    )
    path = ROOT / "adapters/n1_everyday.pt"
    tmp = path.with_suffix(".pending")
    snap = path.with_suffix(".resume")
    start = time.monotonic()
    first = 1
    if resume:
        state = torch.load(snap, map_location="cpu", weights_only=True)
        if any(v != state["meta"][k] for k, v in meta.items() if k != "log"):
            raise ValueError("training inputs changed")
        meta = state["meta"]
        net.load_state_dict(state["weights"])
        opt.load_state_dict(state["opt"])
        sch.load_state_dict(state["sch"])
        rng.setstate(state["rng"])
        torch.set_rng_state(state["random"])
        first = meta["log"][-1]["step"] + 1
        start -= meta["log"][-1]["elapsed"]
    for step in range(first, steps + 1):
        rows, detailed = curriculum(rng, 12)
        compress = detailed and rng.random() < 0.5
        opt.zero_grad(set_to_none=True)
        loss, metrics = objectives(net, rows, detailed, rng, compress)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.6, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if step % 400 == 0 or step in (1, steps):
            entry = dict(
                step=step,
                elapsed=round(time.monotonic() - start, 1),
                loss=round(float(loss.detach()), 5),
                **metrics,
            )
            print(entry, flush=True)
            meta["log"].append(entry)
            torch.save(
                dict(
                    weights=net.state_dict(),
                    opt=opt.state_dict(),
                    sch=sch.state_dict(),
                    rng=rng.getstate(),
                    random=torch.get_rng_state(),
                    meta=meta,
                ),
                tmp,
            )
            tmp.replace(snap)
    torch.save(dict(model=net.state_dict(), d=net.d, length=LENGTH, outcomes=OUTCOMES, forms=FORMS), tmp)
    tmp.replace(path)
    meta["sha256"] = digest(path)
    (ROOT / "results/train_n1_everyday.json").write_text(json.dumps(meta, indent=2), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--resume", action="store_true")
    train(**vars(p.parse_args()))
