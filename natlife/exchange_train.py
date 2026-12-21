"""Adapt a dialogue reader while revisiting ordinary conversation and dispersed referents."""

import argparse
import json
import time
from dataclasses import replace
from random import Random

import torch

from .anchor_train import exercises, objectives
from .concept_train import ROOT
from .continual import digest
from .exchange_lessons import sample as exchange
from .exchange_model import FORMS, ExchangeReader
from .fact_exercises import Exercise
from .fact_model import LENGTH, OUTCOMES
from .neural_dialogue import restore
from .participant_lessons import sample as participant
from .stance_training import lesson
from .timeline import symbols


def samples(rng, size):
    p = rng.random()
    if p < 0.44:
        return exercises(rng, size)
    rows = []
    for _ in range(size):
        sample = exchange if rng.random() < 0.69 else participant
        row = sample(rng)
        if p >= 0.89:
            either = lesson(rng).text
            # Events and short reactions are observations, never automatic requests to recall.
            if rng.random() < 0.5 or len(list(symbols(either))) > 64:
                either = sample(rng).turns[-1]
            row = Exercise("ordinary", row.turns, either, ())
        elif rng.random() < 0.38:
            count = rng.randint(1, 3)
            distractors = tuple(
                rng.choice(
                    (
                        "今天又下雨了",
                        "嗯嗯",
                        "这么说来",
                        "晚点再说",
                        "咱们走吧",
                        "我刚忙完",
                        "风好大",
                        "先这样",
                        "还记得吗",
                        "我有点烦",
                        "你还在吗",
                        "哈哈哈",
                        "才回到家",
                        "我想起来了",
                        "这会有空",
                        "我插一句",
                        "今天过得真快",
                    )
                )
                for _ in range(count)
            )
            slot = rng.randint(0, len(row.turns))
            turns = row.turns[:slot] + distractors + row.turns[slot:]
            refs = tuple((i + (count if i >= slot else 0), a, z) for i, a, z in row.answers)
            row = replace(row, turns=turns, answers=refs)
        rows.append(row)
    return rows, False


def train(steps=36800, threads=2, resume=False):
    seed = 81419
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = Random(seed)
    old = restore("n1_participant")
    if old["forms"] != FORMS[:-1]:
        raise ValueError("invalid donor")
    net = ExchangeReader(old["d"])
    weights = net.state_dict()
    for k, v in old["model"].items():
        if k.startswith("reference.3."):
            weights[k][:-1].copy_(v)
        else:
            weights[k].copy_(v)
    net.load_state_dict(weights)
    young = [p for k, p in net.named_parameters() if k.startswith("reference.")]
    prior = [p for k, p in net.named_parameters() if not k.startswith("reference.")]
    opt = torch.optim.AdamW(
        [dict(params=young, lr=0.00088), dict(params=prior, lr=0.00037)], weight_decay=0.007
    )
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000047)
    report = dict(
        steps=steps,
        batch=12,
        threads=threads,
        seed=seed,
        parameters=sum(p.numel() for p in net.parameters()),
        parent=digest(ROOT / "adapters/n1_participant.pt"),
        data={
            s: digest(ROOT / (s + ".py"))
            for s in (
                "exchange_train",
                "exchange_model",
                "exchange_lessons",
                "anchor_train",
                "participant_lessons",
                "stance_training",
            )
        },
        log=[],
    )
    target = ROOT / "adapters/n1_relay.pt"
    snap = target.with_suffix(".resume")
    tmp = target.with_suffix(".pending")
    start = time.monotonic()
    first = 1
    if resume:
        s = torch.load(snap, weights_only=True, map_location="cpu")
        if any(v != s["report"][k] for k, v in report.items() if k != "log"):
            raise ValueError("training inputs changed")
        report = s["report"]
        net.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        sch.load_state_dict(s["sch"])
        rng.setstate(s["rng"])
        torch.set_rng_state(s["random"])
        first = report["log"][-1]["step"] + 1
        start -= report["log"][-1]["elapsed"]
    for step in range(first, steps + 1):
        rows, detailed = samples(rng, 12)
        opt.zero_grad(set_to_none=True)
        loss, metrics = objectives(net, rows, detailed, rng, detailed and rng.random() < 0.55)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.7, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if step % 500 == 0 or step in (1, steps):
            row = dict(
                step=step,
                elapsed=round(time.monotonic() - start, 1),
                loss=round(float(loss.detach()), 6),
                **metrics,
            )
            print(row, flush=True)
            report["log"].append(row)
            torch.save(
                dict(
                    report=report,
                    model=net.state_dict(),
                    opt=opt.state_dict(),
                    sch=sch.state_dict(),
                    rng=rng.getstate(),
                    random=torch.get_rng_state(),
                ),
                tmp,
            )
            tmp.replace(snap)
    torch.save(dict(model=net.state_dict(), forms=FORMS, d=net.d, outcomes=OUTCOMES, length=LENGTH), tmp)
    tmp.replace(target)
    report["sha256"] = digest(target)
    (ROOT / "results/train_n1_relay.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true")
    train(**vars(ap.parse_args()))
