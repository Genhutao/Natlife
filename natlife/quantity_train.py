"""Learning numerical events using the independent N1 concept vocabulary."""

import argparse
import json
from pathlib import Path
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .quantity_lessons import sample
from .quantity_net import SCHEMA, QuantityReader, code


def data(rows):
    x = code([r.text for r in rows])
    targets = [torch.tensor(col) for col in zip(*(r.target() for r in rows), strict=True)]
    return x, targets


def train(
    name="n1_quantity",
    steps=5300,
    seed=648104,
    base=None,
    rate=0.00144,
    size=36,
    broaden=False,
    anchor=False,
    rehearse=False,
    contrast=False,
    context=False,
):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    rr = Random(seed)
    if not name.startswith("n1_quantity") or not name.replace("_", "").isalnum():
        raise ValueError("invalid name")
    dst = ROOT / "adapters" / (name + ".pt")
    if dst.exists():
        raise FileExistsError(dst)
    report = ROOT / "results" / ("quantity_train_" + name + ".json")
    if report.exists():
        raise FileExistsError(report)
    net = QuantityReader.load(base) if base else QuantityReader.warm()
    net.train()
    net.emb.requires_grad_(False)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=rate, weight_decay=0.006)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=rate * 0.07)
    stats = {
        "steps": steps,
        "seed": seed,
        "rate": rate,
        "size": size,
        "base": base,
        "sources": {
            p.name: digest(p)
            for p in (
                Path(__file__),
                ROOT / "quantity_net.py",
                ROOT / "quantity_lessons.py",
                ROOT / "quantity_digits.py",
            )
        },
        "parameters": sum(p.numel() for p in params),
        "log": [],
    }
    contrast = context or contrast
    make_batch = None
    if anchor or rehearse or contrast:
        from .quantity_anchored import task

        maker = task
        if rehearse or contrast:
            from .quantity_rehearse import rehearse as maker

            stats["sources"]["quantity_rehearse.py"] = digest(ROOT / "quantity_rehearse.py")
            stats["rehearsal"] = True
        if contrast:
            from .quantity_contrast import batch as make_batch

            stats["sources"]["quantity_contrast.py"] = digest(ROOT / "quantity_contrast.py")
            stats["contrast"] = True
            if context:
                from .quantity_context import batch as make_batch

                stats["context"] = True
                stats["sources"]["quantity_context.py"] = digest(ROOT / "quantity_context.py")
        for name_part in (
            "quantity_anchored",
            "quantity_variants",
            "clue_lessons",
            "participant_frame_lessons",
            "felt_lessons",
            "role_goal_examples",
        ):
            stats["sources"][name_part + ".py"] = digest(ROOT / (name_part + ".py"))
        stats["anchor"] = True
    elif broaden:
        from .quantity_variants import broader

        maker = broader
        stats["sources"]["quantity_variants.py"] = digest(ROOT / "quantity_variants.py")
    else:
        maker = sample
    stats["broaden"] = broaden
    stats["parent_sha256"] = digest(ROOT / "adapters" / ((base or "n1_sprout_clues") + ".pt"))
    start = monotonic()
    correct = total = 0
    for i in range(1, steps + 1):
        rows = make_batch(rr, size) if make_batch else [maker(rr) for _ in range(size)]
        x, targets = data(rows)
        outputs = net(*x)
        loss = sum(
            F.cross_entropy(o, t, label_smoothing=0.006)
            for o, t in zip(outputs[:3], targets[:3], strict=True)
        )
        ptr = F.cross_entropy(outputs[-1].flatten(0, 1), targets[-1].flatten(), reduction="none")
        loss = loss + 1.5 * (ptr * torch.where(targets[-1].flatten() == 0, 0.63, 1.8)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.5, error_if_nonfinite=True)
        opt.step()
        sch.step()
        with torch.no_grad():
            ok = torch.cat(
                [(a.argmax(-1) == b).reshape(size, -1) for a, b in zip(outputs, targets, strict=True)],
                1,
            )
            correct += int(ok.all(1).sum())
            total += size
        if i % 250 == 0 or i == steps or i == 1:
            row = {
                "step": i,
                "elapsed": round(monotonic() - start, 2),
                "loss": round(float(loss.detach()), 5),
                "exact": correct,
                "total": total,
            }
            stats["log"].append(row)
            print(row, flush=True)
            correct = total = 0
        if i in (1500, steps):
            dest = dst if i == steps else dst.with_name(name + "_early.pt")
            if dest.exists():
                raise FileExistsError(dest)
            tmp = dest.with_suffix(".part")
            torch.save({"schema": SCHEMA, "model": net.state_dict()}, tmp)
            tmp.replace(dest)
    stats["sha256"] = digest(dst)
    with report.open("x", encoding="utf8") as stream:
        stream.write(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="n1_quantity")
    parser.add_argument("--steps", type=int, default=5300)
    parser.add_argument("--seed", type=int, default=648104)
    parser.add_argument("--base")
    course = parser.add_mutually_exclusive_group()
    course.add_argument("--broaden", action="store_true")
    course.add_argument("--anchor", action="store_true")
    course.add_argument("--rehearse", action="store_true")
    course.add_argument("--contrast", action="store_true")
    course.add_argument("--context", action="store_true")
    parser.add_argument("--rate", type=float, default=0.00144)
    parser.add_argument("--size", type=int, default=36)
    train(**vars(parser.parse_args()))
