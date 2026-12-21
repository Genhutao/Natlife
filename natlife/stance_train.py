"""Joint N1 fine-tuning for reported affect, current emotional state and invitation."""

import argparse
import json
import time
from random import Random

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .stance import LABELS, Empathy
from .stance_training import lesson
from .timeline import batch_text


def batch(rng, n, tone=False, felt=False):
    choice = rng.random() if felt else 0
    if felt and choice < 0.56:
        from .felt_lessons import sample

        rows = [sample(rng) for _ in range(n)]
    elif tone or (felt and choice < 0.78):
        from .tone_training import paired

        rows = paired(rng, n)
    else:
        rows = [lesson(rng) for _ in range(n)]
    ids, lengths = batch_text([r.text for r in rows])
    labels = [
        torch.tensor([values.index(getattr(row, field)) for row in rows])
        for values, field in zip(LABELS, ("mood", "intent", "owner"), strict=True)
    ]
    return ids, lengths, labels


def train(steps=18500, threads=2, resume=False, tone=False, felt=False):
    torch.set_num_threads(threads)
    seed = 3917149 if tone else 3917103
    name = "n1_tone" if tone else "n1_stance"
    parent_name = "n1_stance" if tone else "n1_nuance"
    if felt:
        if tone:
            raise ValueError("only one extension at a time")
        seed, name, parent_name = 4985830, "n1_felt", "n1_tone"
    rng = Random(seed)
    torch.manual_seed(seed)
    parent = ROOT / f"adapters/{parent_name}.pt"
    old = json.loads((ROOT / f"results/train_{parent_name}.json").read_text(encoding="utf8"))
    if old["sha256"] != digest(parent):
        raise ValueError("model changed")
    net = Empathy()
    state = torch.load(parent, map_location="cpu", weights_only=True)["model"]
    keys = net.state_dict()
    net.load_state_dict(
        {k: v for k, v in state.items() if k in keys and keys[k].shape == v.shape}, strict=False
    )
    fresh = [p for name, p in net.named_parameters() if name not in state and p.requires_grad]
    inherited = [p for name, p in net.named_parameters() if name in state and p.requires_grad]
    opt = torch.optim.AdamW(
        [
            dict(params=inherited, lr=0.00030 if felt else 0.00036 if tone else 0.00050),
            dict(params=fresh, lr=0.00145),
        ],
        weight_decay=0.011,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000080)
    path = ROOT / f"adapters/{name}.pt"
    snap = path.with_suffix(".resume")
    report = dict(
        seed=seed,
        threads=threads,
        steps=steps,
        batch=36,
        parent=digest(parent),
        parameters=sum(p.numel() for p in net.parameters()),
        trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
        data={
            k: digest(ROOT / (k + ".py"))
            for k in (
                "stance_lessons",
                "stance_training",
                "discourse_data",
                "nuance_data",
                "speaker_data",
                "stance",
            )
        },
        log=[],
    )
    if felt:
        report["data"]["felt_lessons"] = digest(ROOT / "felt_lessons.py")
    if tone or felt:
        report["data"]["tone_training"] = digest(ROOT / "tone_training.py")
    first = 1
    start = time.monotonic()
    if resume:
        state = torch.load(snap, weights_only=True, map_location="cpu")
        if any(v != state["report"][k] for k, v in report.items() if k != "log"):
            raise ValueError("inputs changed")
        report = state["report"]
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        torch.set_rng_state(state["random"])
        rng.setstate(state["rng"])
        start -= report["log"][-1]["elapsed"]
        first = report["log"][-1]["step"] + 1
    for i in range(first, steps + 1):
        ids, lengths, labels = batch(rng, report["batch"], tone, felt)
        ids.masked_fill_((ids >= 8) & (torch.rand(ids.shape) < 0.034), 3)
        *out, w, aux = net(ids, lengths)
        loss = 0.004 * aux + 0.004 * w.mean((0, 1)).square().sum()
        for pred, gold, scale in zip(out, labels, (1.0, 1.15, 0.7), strict=True):
            loss = loss + scale * F.cross_entropy(pred, gold, label_smoothing=0.022)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.25, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if i == 1 or i % 250 == 0 or i == steps:
            row = dict(
                step=i,
                elapsed=round(time.monotonic() - start, 1),
                loss=round(float(loss.detach()), 5),
                train_hits=[int((x.argmax(1) == y).sum()) for x, y in zip(out, labels, strict=True)],
            )
            report["log"].append(row)
            print(row, flush=True)
        if i % 1000 == 0 or i == steps:
            tmp = path.with_suffix(".pending")
            torch.save(
                dict(
                    model=net.state_dict(),
                    report=report,
                    opt=opt.state_dict(),
                    sched=sched.state_dict(),
                    rng=rng.getstate(),
                    random=torch.get_rng_state(),
                ),
                tmp,
            )
            tmp.replace(snap)
    torch.save(dict(model=net.state_dict(), labels=LABELS), tmp)
    tmp.replace(path)
    report["sha256"] = digest(path)
    (ROOT / f"results/train_{name}.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--steps", type=int, default=18500)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--tone", action="store_true")
    p.add_argument("--felt", action="store_true")
    train(**vars(p.parse_args()))
