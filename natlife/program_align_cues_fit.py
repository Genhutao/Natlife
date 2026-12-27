"""Single-threaded intervention training from the original frozen writer."""

from __future__ import annotations

import argparse
import json
from random import Random
from time import monotonic

import torch

from .continual import digest
from .program_align_cues import Cues, attach
from .program_align_cues_data import batches, diagnose, objective, package
from .program_align_fit import PARENT, ROOT, manifest, path
from .program_align_lowmem import checkpoint
from .program_binder_fit import peak_mb, save_new
from .program_reason_fit import memory
from .program_repair_run import writer

ARCHITECTURE = "paired_causal_span_attention"
FILES = (
    "program_align_cues.py",
    "program_align_cues_course.py",
    "program_align_cues_data.py",
    "program_align_cues_fit.py",
    "program_align_language_data.py",
    "program_align_lowmem.py",
)


def sources():
    return {name: digest(ROOT / name) for name in FILES}


def fit(tag, seed, epochs, batch):
    if not 1 <= batch <= 6 or not 1 <= epochs <= 24:
        raise ValueError("expected 1–6 pairs per batch and 1–24 epochs")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    initial = checkpoint(starting=True)
    print("initial MiB", initial, flush=True)
    start = monotonic()
    target, summary = path(tag, ".pt"), path(tag, "_training.json", report=True)
    if target.exists() or summary.exists():
        raise FileExistsError(tag)
    torch.manual_seed(seed)
    rng = Random(seed)
    parent, meta = manifest()
    stamp = sources()
    reference = writer(PARENT)
    data = package(reference, meta, seed, epochs)
    checkpoint()
    print("prepared", data["stats"]["minimal_pairs"], "peak MiB", memory(), flush=True)
    head = Cues(len(reference.vocab) + 2 + len(data["extra"]), len(reference.symbols))
    model = attach(reference, head, data["extra"]).net.eval()
    if {id(p) for p in model.parameters() if p.requires_grad} != {
        id(p) for p in head.parameters()
    }:
        raise ValueError("unplanned trainable parameters")
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=0.0017, weight_decay=0.006, foreach=False
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=0.00026
    )
    before = diagnose(model, data["monitor"], seed)
    if before["parent"] != before["adapted"]:
        raise ValueError("zero initialization mismatch")
    print("zero-head monitor", before, flush=True)
    history = []
    for epoch in range(epochs):
        started = monotonic()
        pairs = steps = loss_sum = 0
        metrics = torch.zeros(5, dtype=torch.float64)
        for pack in batches(data, epoch, batch, rng):
            checkpoint()
            optimizer.zero_grad(set_to_none=True)
            loss, stats = objective(model, data, pack, rng)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training step")
            loss.backward()
            if not steps:
                if any(p.grad is not None for p in model.frozen.parameters()):
                    raise ValueError("reference changed")
                if any(p.grad is None for p in head.parameters()):
                    raise ValueError("missing gradient")
            torch.nn.utils.clip_grad_norm_(
                head.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            metrics += stats
            steps += 1
            pairs += len(pack)
            loss_sum += float(loss.detach())
            if steps == 1 or steps % 200 == 0:
                print(
                    "epoch",
                    epoch + 1,
                    "step",
                    steps,
                    "pairs",
                    pairs,
                    "peak MiB",
                    memory(),
                    flush=True,
                )
        schedule.step()
        if 2 * pairs != len(data["rows"]) + 2 * len(data["curriculum"][epoch]):
            raise ValueError("incomplete program sampling")
        visible, mass, old, new, both = metrics.tolist()
        history.append(
            {
                "epoch": epoch + 1,
                "pairs": pairs,
                "steps": steps,
                "loss": round(loss_sum / steps, 7),
                "directions": 2 * pairs,
                "aligned_spans": int(visible),
                "attended_mass": round(mass / max(1, visible), 6),
                "old_first_divergence": int(old),
                "new_first_divergence": int(new),
                "new_both_directions": int(both),
                "seconds": round(monotonic() - started, 2),
                "peak_commit_mb": memory(),
            }
        )
        print("epoch summary", history[-1], flush=True)
    after = diagnose(model, data["monitor"], seed)
    print("final monitor", after, flush=True)
    if (
        parent != manifest()[0]
        or stamp != sources()
        or not all(torch.isfinite(p).all() for p in model.parameters())
        or not head.emit.weight.detach().any()
    ):
        raise ValueError("training drift or unusable weights")
    description = {
        "tag": tag,
        "architecture": ARCHITECTURE,
        "origin": parent,
        "sources": stamp,
        "seed": seed,
        "epochs": epochs,
        "batch_pairs": batch,
        "threads": 1,
        "torch": str(torch.__version__),
        "training": data["stats"],
        "history": history,
        "diagnostic_scope": "Reference prefixes, selected views from the old course, held only from the additional fit. The parent saw them. The swapped and masked interventions change only the new head.",
        "initial": before,
        "final": after,
        "trainable": sum(p.numel() for p in head.parameters()),
        "frozen": sum(p.numel() for p in model.frozen.parameters()),
        "peak_mb": peak_mb(),
        "peak_commit_mb": memory(),
        "elapsed": round(monotonic() - start, 2),
    }
    save_new(
        {"head": head.state_dict(), "extra": data["extra"], "report": description},
        target,
    )
    with summary.open("x", encoding="utf8") as file:
        json.dump(
            {**description, "sha256": digest(target)},
            file,
            ensure_ascii=False,
            indent=2,
        )
    print("complete", summary.name, digest(target), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--seed", type=int, default=735191)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=5)
    fit(**vars(parser.parse_args()))
