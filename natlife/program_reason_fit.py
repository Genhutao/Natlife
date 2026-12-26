"""Fit the comparison reader and the two-pass policy. No evaluation imports."""

from __future__ import annotations

import argparse
import re
from random import Random
from time import monotonic

import torch

from .continual import digest
from .induction_eval import commit
from .program_binder_fit import RESULTS, ROOT, STORE, metadata, peak_mb, save_new
from .program_reason import Reasoner
from .program_reason_data import batches, compile_course, training
from .program_shape_fit import sources as inherited

EXTRA = (
    "program_reason.py",
    "program_reason_fit.py",
    "program_reason_course.py",
    "program_reason_data.py",
    "program_general_course.py",
    "program_semantic_course.py",
    "program_shape_run.py",
)
SEED = 179137


def sources():
    return {**inherited(), **metadata(), **{f: digest(ROOT / f) for f in EXTRA}}


def path(tag, suffix, folder=STORE):
    if not re.fullmatch("[a-z][a-z0-9_]{0,15}", tag):
        raise ValueError("short run name required")
    return folder / f"program_reason_{tag}{suffix}"


def transfer(net, spec, package):
    """Expand vocabulary and action heads by identity; never silently permute a label."""
    if package["symbols"] != spec["symbols"][: len(package["symbols"])]:
        raise ValueError("new grammar does not preserve parent actions")
    if not all(spec["tags"].get(tag) == i for tag, i in package["tags"].items()):
        raise ValueError("parent field meaning drift")
    old = package["weights"]
    states = net.engine.state_dict()
    aligned = [(i, package["vocab"].get(word, 1)) for word, i in spec["vocab"].items()]
    targets, original = zip(*aligned, strict=True)
    with torch.no_grad():
        for name, value in states.items():
            source = old[name]
            if name in (
                "words.weight",
                "reader.letters.weight",
                "shape.reader.letters.weight",
            ):
                value[:2].copy_(source[:2])
                value[list(targets)] = source[list(original)]
            elif source.shape == value.shape:
                value.copy_(source)
            elif name in (
                "field.weight",
                "emit.weight",
                "emit.bias",
                "shape.emit.weight",
                "prev.weight",
                "parent.weight",
            ):
                value[: len(source)].copy_(source)
            else:
                raise ValueError("unexpected changed shape " + name)
    net.engine.load_state_dict(states)
    return sum(i > 1 for i in original)


def initialize(data, pilot):
    widths = []
    origin = None
    if not pilot:
        from .program_shape_run import provenance

        model, report, saved = provenance("a")
        package = torch.load(model, map_location="cpu", weights_only=True)
        if (
            dict(**package.pop("report"), sha256=digest(model)) != saved
            or saved["manifest"] != data["manifest"]["inherited"]
        ):
            raise ValueError("parent provenance changed")
        widths = saved["factor_widths"]
        origin = {"model": digest(model), "report": digest(report)}
    net = Reasoner(data["spec"], widths, data["stats"]["semantic_count"])
    if not pilot:
        origin["shared_terms"] = transfer(net, data["spec"], package)
    return net, widths, origin


def memory():
    try:
        import psutil
    except ImportError:
        return peak_mb()
    info = psutil.Process().memory_info()
    return round(getattr(info, "peak_pagefile", info.rss) / (1024 * 1024), 1)


def optimize(net, data, rng, epochs, size, pilot):
    net.train()
    backbone = [p for p in net.engine.parameters() if p.requires_grad]
    added = [p for k, p in net.named_parameters() if not k.startswith("engine.")]
    opt = torch.optim.AdamW(
        [
            {"params": backbone, "lr": 0.004 if pilot else 0.0012},
            {"params": added, "lr": 0.0035},
        ],
        weight_decay=0.004,
        foreach=False,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00017)
    for epoch in range(1, epochs + 1):
        stats = torch.zeros(8, dtype=torch.long)
        t0 = monotonic()
        cost = steps = 0
        for args in batches(data, rng, size, epoch, epochs):
            opt.zero_grad(set_to_none=True)
            loss, hits = net.objective(*args)
            loss.backward()
            if epoch == 1 and not steps:
                gaps = [
                    k
                    for k, p in net.named_parameters()
                    if (p.grad is not None) != p.requires_grad
                ]
                if gaps:
                    raise ValueError(f"gradient coverage {gaps}")
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            stats += hits
            cost += float(loss.detach())
            steps += 1
        schedule.step()
        n, a, b, f, u, v, h, d = stats.tolist()
        yield {
            "epoch": epoch,
            "loss": round(cost / steps, 6),
            "programs": len(data["rows"]),
            "positions": n,
            "draft": a,
            "teacher_revision": b,
            "forks": f,
            "draft_forks": u,
            "revised_forks": v,
            "aligned": h,
            "detected": d,
            "peak_mb": peak_mb(),
            "peak_commit_mb": memory(),
            "seconds": round(monotonic() - t0, 2),
        }


def fit(tag, pilot, epochs, batch, seed):
    target, log, report = (
        path(tag, ".pt"),
        path(tag, "_epochs.json"),
        path(tag, "_training.json", RESULTS),
    )
    if any(f.exists() for f in (target, log, report)):
        raise FileExistsError("run label already started")
    if epochs < 1 or batch < 1:
        raise ValueError("positive dimensions")
    start = monotonic()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    rng = Random(seed)
    extra = sources()
    data = compile_course(*training(pilot))
    net, widths, origin = initialize(data, pilot)
    params = sum(p.numel() for p in net.parameters())
    active = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(
        "prepared",
        data["stats"],
        "parameters",
        params,
        active,
        "peak",
        memory(),
        flush=True,
    )
    history = []
    for row in optimize(net, data, rng, epochs, batch, pilot):
        history.append(dict(**row, elapsed=round(monotonic() - start, 2)))
        commit(log, history)
        if row["epoch"] in (1, epochs) or row["epoch"] % 5 == 0:
            print(history[-1], flush=True)
    if extra != sources() or not all(p.isfinite().all() for p in net.parameters()):
        raise ValueError("source or model drift")
    description = {
        "architecture": "reason",
        "tag": tag,
        "seed": seed,
        "epochs": epochs,
        "batch": batch,
        "cpu_threads": 1,
        "torch": str(torch.__version__),
        "parent": origin,
        "manifest": data["manifest"],
        "training": data["stats"],
        "parameters": params,
        "gradient_connected": active,
        "fixed_parameters": params - active,
        "steps": history,
        "factor_widths": widths,
        "sources": extra,
        "peak_mb": peak_mb(),
        "peak_commit_mb": memory(),
    }
    save_new(dict(**data["spec"], weights=net.state_dict(), report=description), target)
    commit(report, dict(**description, sha256=digest(target)))
    print("trained", report.name, digest(target), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("tag")
    cli.add_argument("--pilot", action="store_true")
    cli.add_argument("--epochs", type=int, default=20)
    cli.add_argument("--batch", type=int, default=16)
    cli.add_argument("--seed", type=int, default=SEED)
    fit(**vars(cli.parse_args()))
