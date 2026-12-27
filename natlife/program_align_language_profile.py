"""Bounded memory trial on long old-course batches. Discard all trial weights."""

from __future__ import annotations

import argparse
import json
from random import Random
from time import monotonic

import torch

from .continual import digest
from .program_align_fit import PARENT, ROOT, manifest, path
from .program_align_language import Language, attach
from .program_align_language_data import prepare, pretrain, tune
from .program_align_language_fit import sources
from .program_align_lowmem import checkpoint
from .program_binder_fit import peak_mb
from .program_reason_fit import memory
from .program_repair_run import writer


def profile(tag):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    seed = 423911
    torch.manual_seed(seed)
    rng = Random(seed)
    start = monotonic()
    initial = checkpoint(starting=True)
    print("free MiB", initial, flush=True)
    log = path(tag, "_profile.json", report=True)
    if log.exists():
        raise FileExistsError(log)
    origin, meta = manifest()
    reference = writer(PARENT)
    data = prepare(reference, meta, seed)
    encoder = Language()
    model = attach(reference, encoder).net
    opt = torch.optim.AdamW(encoder.parameters(), lr=0.0002, foreach=False)
    losses = []
    for stage in ("language", "causal"):
        for dimension in ("text", "actions"):
            checkpoint()
            rows = sorted(
                data["rows"],
                reverse=True,
                key=lambda r: max(map(len, r[0])) if dimension == "text" else len(r[2]),
            )[: 16 if stage == "language" else 8]
            # Both views are drawn from the two longest actual course descriptions.
            pack = [(sorted(r[0], key=len, reverse=True)[:2], *r[1:]) for r in rows]
            opt.zero_grad(set_to_none=True)
            loss = (
                pretrain(model, data, pack, rng)
                if stage == "language"
                else tune(model, pack, rng)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                encoder.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            losses.append(
                {
                    "stage": stage,
                    "axis": dimension,
                    "batch": len(pack),
                    "max_text": max(len(r[0][0]) for r in pack),
                    "max_actions": max(len(r[2]) for r in pack),
                    "loss": float(loss.detach()),
                    "peak_commit_mb": memory(),
                }
            )
            print(losses[-1], flush=True)
    result = {
        "scope": "Old teaching materials only. Four stress-test updates. No weights retained.",
        "initial_mib": initial,
        "programs": len(data["rows"]),
        "batches": losses,
        "peak_mb": peak_mb(),
        "peak_commit_mb": memory(),
        "elapsed": round(monotonic() - start, 2),
        "trainable": sum(p.numel() for p in encoder.parameters()),
        "threads": 1,
        "course": origin["course"],
        "sources": sources(),
        "script": digest(ROOT / "program_align_language_profile.py"),
    }
    with log.open("x", encoding="utf8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("peak commit MiB", result["peak_commit_mb"], digest(log), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    profile(**vars(p.parse_args()))
