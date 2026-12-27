"""Train only a pointer head using the exact fix1 course and its old shadow folds."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from random import Random
from time import monotonic

from .program_align_guard import configure, guard

ROOT = Path(__file__).resolve().parent
PARENT = "fix1"
STRENGTH = 2.0


def path(tag, suffix, *, report=False):
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,8}", tag):
        raise ValueError("short local label required")
    return ROOT / ("results" if report else "adapters") / f"program_align_{tag}{suffix}"


def sources():
    from .continual import digest
    from .program_repair_fit import sources as ancestry

    names = (
        "program_align.py",
        "program_align_data.py",
        "program_align_guard.py",
        "program_align_fit.py",
        "program_repair_run.py",
    )
    return {**ancestry(), **{n: digest(ROOT / n) for n in names}}


def manifest():
    from .continual import digest
    from .program_repair_run import provenance

    model, report, meta = provenance(PARENT)
    return {
        "model": digest(model),
        "report": digest(report),
        "course": meta["manifest"]["training"],
        "shadow": meta["shadow"],
        "sources": sources(),
    }, meta


def samples(writer, meta, seed, limit):
    from .program_align_data import collect
    from .program_repair_fit import drafts
    from .program_rephrase_course import training

    spec = meta["manifest"]
    guard(512)
    rows, course = training(spec["seed"], spec["copies"])
    if course != spec:
        raise ValueError("course drift")
    guard(384)
    data, stamps = drafts(meta["shadow"]["tag"], rows, spec)
    if stamps != meta["shadow"]["receipts"]:
        raise ValueError("changed shadow folds")
    guard(256)
    return collect(rows, data, writer, seed, limit, guard)


def fit(tag, epochs, batch, seed, limit):
    import torch

    from .continual import digest
    from .program_align import Alignment
    from .program_align_data import batches, objective
    from .program_binder_fit import peak_mb, save_new
    from .program_reason_fit import memory
    from .program_repair_run import writer

    if min(epochs, batch, limit) < 1 or batch > 12:
        raise ValueError("positive dimensions and batches of at most twelve required")
    dest = path(tag, ".pt")
    report = path(tag, "_training.json", report=True)
    if dest.exists() or report.exists():
        raise FileExistsError(tag)
    start = monotonic()
    torch.manual_seed(seed)
    rng = Random(seed)
    origin, meta = manifest()
    parent = writer(PARENT)
    parent.net.eval().requires_grad_(False)
    head = Alignment(parent.tags, len(parent.symbols))
    print("resource", guard(), "MiB free, verified parent", origin["model"], flush=True)
    rows, stats = samples(parent, meta, seed, limit)
    print("training", stats, "free MiB", guard(), flush=True)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=0.003, weight_decay=0.003, foreach=False
    )
    history = []
    for epoch in range(1, epochs + 1):
        t0 = monotonic()
        counts = torch.zeros(6, dtype=torch.long)
        steps = 0
        total = 0.0
        for pack in batches(rows, parent.vocab, rng, batch):
            guard()
            optimizer.zero_grad(set_to_none=True)
            loss, hits = objective(parent.net, head, pack)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            loss.backward()
            if any(w.grad is None for w in head.parameters()):
                raise ValueError("disconnected pointer parameter")
            torch.nn.utils.clip_grad_norm_(
                head.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            steps += 1
            counts += hits
            total += loss.item()
        steps_stats = dict(
            zip(
                (
                    "tokens",
                    "correct",
                    "shifted",
                    "shifted_correct",
                    "unmatched",
                    "unmatched_correct",
                ),
                counts.tolist(),
                strict=True,
            )
        )
        history.append(
            dict(
                epoch=epoch,
                steps=steps,
                loss=round(total / steps, 6),
                seconds=round(monotonic() - t0, 2),
                **steps_stats,
            )
        )
        print(history[-1], "free MiB", guard(), flush=True)
    if origin != manifest()[0] or not all(
        torch.isfinite(w).all() for w in head.parameters()
    ):
        raise ValueError("provenance or numerical drift")
    description = {
        "tag": tag,
        "architecture": "causal_subtree_pointer",
        "seed": seed,
        "limit": limit,
        "epochs": epochs,
        "batch": batch,
        "threads": torch.get_num_threads(),
        "torch": str(torch.__version__),
        "strength": STRENGTH,
        "origin": origin,
        "stats": stats,
        "history": history,
        "trainable": sum(w.numel() for w in head.parameters()),
        "frozen": sum(w.numel() for w in parent.net.parameters()),
        "peak_mb": peak_mb(),
        "peak_commit_mb": memory(),
        "seconds": round(monotonic() - start, 2),
    }
    save_new({"head": head.state_dict(), "report": description}, dest)
    with report.open("x", encoding="utf8") as f:
        json.dump(
            dict(**description, sha256=digest(dest)), f, indent=2, ensure_ascii=False
        )
    print("complete", report.name, digest(dest), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--seed", type=int, default=371291)
    p.add_argument("--limit", type=int, default=1024)
    args = p.parse_args()
    configure()
    fit(**vars(args))
