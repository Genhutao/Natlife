"""Mixed teacher pretraining followed by causal action adaptation, on one CPU thread."""

from __future__ import annotations

import argparse
import json
from random import Random
from time import monotonic

import torch

from .continual import digest
from .program_align_fit import PARENT, ROOT, manifest, path
from .program_align_language import Language, attach
from .program_align_language_data import groups, monitor, prepare, pretrain, tune
from .program_align_lowmem import checkpoint
from .program_binder_fit import peak_mb, save_new
from .program_reason_fit import memory
from .program_repair_run import writer

FILES = (
    "program_align_language.py",
    "program_align_language_data.py",
    "program_align_language_fit.py",
    "program_align_lowmem.py",
)
ARCHITECTURE = "mixed_question_ast_language"


def sources():
    return {f: digest(ROOT / f) for f in FILES}


def train_stage(model, encoder, data, rng, kind, epochs, batch, history):
    if kind not in ("pretrain", "causal"):
        raise ValueError("unknown stage")
    lexical = kind == "pretrain"
    lr = 0.0016 if lexical else 0.00042
    optimizer = torch.optim.AdamW(
        encoder.parameters(), lr=lr, weight_decay=0.008, foreach=False
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=lr * 0.25
    )
    for epoch in range(1, epochs + 1):
        start = monotonic()
        cost, steps, count = 0.0, 0, 0
        for pack in groups(data["rows"], batch, rng, hard=lexical and epoch % 2 == 0):
            checkpoint()
            optimizer.zero_grad(set_to_none=True)
            loss = (
                pretrain(model, data, pack, rng) if lexical else tune(model, pack, rng)
            )
            if not torch.isfinite(loss):
                raise ValueError("nonfinite language objective")
            loss.backward()
            if steps == 0:
                if any(p.grad is None for p in encoder.parameters()):
                    raise ValueError("language gradient gap")
                if any(
                    p.grad is not None
                    for p in model.parameters()
                    if not p.requires_grad
                ):
                    raise ValueError("frozen writer gradient")
            torch.nn.utils.clip_grad_norm_(
                encoder.parameters(), 0.9, error_if_nonfinite=True
            )
            optimizer.step()
            steps += 1
            count += len(pack)
            cost += float(loss.detach())
        schedule.step()
        if count != len(data["rows"]):
            raise ValueError("program sampling drift")
        history.append(
            {
                "stage": kind,
                "epoch": epoch,
                "steps": steps,
                "programs": count,
                "loss": round(cost / steps, 7),
                "seconds": round(monotonic() - start, 2),
                "peak_commit_mb": memory(),
            }
        )
        print(history[-1], "available MiB", checkpoint(), flush=True)


def fit(tag, seed, pretrain_epochs, tune_epochs, batch):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print("free MiB", checkpoint(starting=True), flush=True)
    if min(pretrain_epochs, tune_epochs, batch) <= 0 or batch > 12:
        raise ValueError("positive dimensions and a batch of at most 12 required")
    dest = path(tag, ".pt")
    report = path(tag, "_training.json", report=True)
    if dest.exists() or report.exists():
        raise FileExistsError(tag)
    start = monotonic()
    torch.manual_seed(seed)
    rng = Random(seed)
    ancestor, meta = manifest()
    stamp = sources()
    reference = writer(PARENT)
    data = prepare(reference, meta, seed)
    checkpoint()
    encoder = Language()
    model = attach(reference, encoder).net
    live = {id(p) for p in model.parameters() if p.requires_grad}
    if live != {id(p) for p in encoder.parameters()}:
        raise ValueError("trainable parameters outside language encoder")
    if any(p.requires_grad for p in model.engine.words.raw.parameters()):
        raise ValueError("unfrozen lexical table")
    result = {"parent": monitor(model, data["monitor"], seed)}
    print(
        "supervision",
        data["stats"]["programs"],
        data["stats"]["monitor"],
        result,
        flush=True,
    )
    history = []
    train_stage(
        model, encoder, data, rng, "pretrain", pretrain_epochs, batch * 2, history
    )
    result["pretrain"] = monitor(model, data["monitor"], seed)
    print("pretraining monitor", result["pretrain"], flush=True)
    train_stage(model, encoder, data, rng, "causal", tune_epochs, batch, history)
    result["causal"] = monitor(model, data["monitor"], seed)
    print("causal monitor", result["causal"], flush=True)
    if (
        ancestor != manifest()[0]
        or stamp != sources()
        or not all(torch.isfinite(p).all() for p in model.parameters())
    ):
        raise ValueError("language training drift")
    description = {
        "tag": tag,
        "architecture": ARCHITECTURE,
        "origin": ancestor,
        "sources": stamp,
        "seed": seed,
        "threads": 1,
        "torch": str(torch.__version__),
        "pretrain_epochs": pretrain_epochs,
        "tune_epochs": tune_epochs,
        "batch": batch,
        "stats": data["stats"],
        "monitor": result,
        "history": history,
        "trainable": sum(p.numel() for p in encoder.parameters()),
        "frozen": sum(p.numel() for p in model.parameters() if not p.requires_grad),
        "peak_mb": peak_mb(),
        "peak_commit_mb": memory(),
        "seconds": round(monotonic() - start, 2),
    }
    save_new({"language": encoder.state_dict(), "report": description}, dest)
    with report.open("x", encoding="utf8") as f:
        json.dump(
            {**description, "sha256": digest(dest)}, f, ensure_ascii=False, indent=2
        )
    print("complete", report.name, digest(dest), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--seed", type=int, default=423911)
    p.add_argument("--pretrain-epochs", type=int, default=6)
    p.add_argument("--tune-epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=8)
    fit(**vars(p.parse_args()))
