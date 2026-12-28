"""Consolidate code LoRA with wake/sleep replay, LR rewarm/decay and MER.

Paper adaptations (scaled to this 0.3B LoRA course):
- Ibrahim et al. 2024 (arXiv:2403.08763): learning-rate re-warming,
  re-decaying and replay of previous data.
- Abbes et al. 2025 (arXiv:2508.01908): replay plus periodic Reptile
  interpolation. The paper uses k=500 and epsilon=0.1; this module defaults
  to k=100 to align with the existing 100-step durable checkpoints.
- Behrouz et al. 2026 (arXiv:2606.03979): wake learning followed by a longer
  offline replay phase. This is replay consolidation, not RL dreaming.

This is a separate trainer. It does not alter the source hashes of an active
run. Gains are claims only after the frozen code, memory and challenge gates
compare the child with the same parent and step budget.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from math import cos, pi
from time import monotonic

import torch

from .joint_fit import (
    RATES, continuation, hashes, persist, recall_loss, recover, summarize, update,
)
from .joint_scenes import ROOT, write_once
from .sleep_course import schedule as wake_sleep_schedule

STORE = ROOT / "adapters"
MATERIALS = (
    "consolidated_code_fit.py", "sleep_course.py", "public_code.py",
    "mbpp_code.py", "public_code_course.py", "code_archive.py",
    "code_course.py", "code_fit.py", "program_teacher.py",
    "breadth_course.py", "breadth_fit.py", "fork_archive.py",
    "studio_forks.py", "visit_course.py", "visit_eval.py",
)


def validate(*, rank, threads, interval, meta_every, meta_rate, warmup, floor, stop):
    if min(rank, threads, interval, meta_every) < 1 or rank < 192:
        raise ValueError("training options")
    if not 0.0 <= meta_rate < 1.0 or not 0.0 < floor <= 1.0 or not 0.0 <= warmup < 1.0:
        raise ValueError("schedule options")
    if meta_rate > 0 and interval % meta_every:
        raise ValueError("durable checkpoints must align with meta updates")
    if stop and (stop < 0 or (meta_rate > 0 and stop % meta_every)):
        raise ValueError("stop must end on a meta boundary")


def lr_multiplier(step, total, warmup=0.05, floor=0.05):
    """Linear rewarm followed by cosine re-decay over one fixed course."""
    if total < 1 or not 1 <= step <= total or not 0 <= warmup < 1 or not 0 < floor <= 1:
        raise ValueError("invalid learning-rate schedule")
    warm = max(1, int(round(total * warmup))) if warmup else 0
    if warm and step <= warm:
        return floor + (1.0 - floor) * step / warm
    if total == warm:
        return 1.0
    progress = (step - warm) / (total - warm)
    return floor + (1.0 - floor) * 0.5 * (1.0 + cos(pi * progress))


def set_lr(opt, names, rates, multiplier):
    if multiplier <= 0:
        raise ValueError("learning-rate multiplier")
    for group, name in zip(opt.param_groups, names, strict=True):
        group["lr"] = rates[name] * multiplier


@torch.no_grad()
def reconcile(params, anchor, rate):
    """Apply Reptile ``anchor + rate * (current - anchor)`` in place."""
    if not 0.0 <= rate <= 1.0 or len(params) != len(anchor):
        raise ValueError("invalid Reptile reconciliation")
    squared = 0.0
    for p, old in zip(params, anchor, strict=True):
        if p.shape != old.shape:
            raise ValueError("parameter anchor drift")
        delta = p.detach() - old
        squared += float(delta.square().sum())
        if rate == 0.0:
            continue
        # anchor + rate * (current - anchor)
        p.mul_(rate).add_(old, alpha=1.0 - rate)
    return squared ** 0.5


def anchor_params(params):
    return [p.detach().clone() for p in params]


def meta_diagnostics(trace):
    """Summarize periodic Reptile events without copying parameter tensors."""
    rows = [item["mer"] for item in trace if isinstance(item, dict) and isinstance(item.get("mer"), dict)]
    if not rows:
        return dict(count=0, last=None, max_distance=0.0, mean_distance=0.0)
    distances = [float(row["distance"]) for row in rows]
    return dict(count=len(rows), last=rows[-1], max_distance=max(distances),
                mean_distance=sum(distances) / len(distances))


def train(
    tag, archive, threads, rank, interval, stop, seed, *, parent_tag,
    wake=24, meta_every=100, meta_rate=0.1, warmup=0.05, floor=0.05,
):
    if not tag.isalnum() or not parent_tag.isalnum() or not archive.isalnum():
        raise ValueError("invalid names")
    validate(rank=rank, threads=threads, interval=interval, meta_every=meta_every,
             meta_rate=meta_rate, warmup=warmup, floor=floor, stop=stop)
    rates = RATES

    def version():
        extra = {"natlife/" + p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in MATERIALS}
        return dict(hashes(), **extra)

    from fusion.frozen import FrozenAdhara

    dst = STORE / (tag + ".pt")
    report = ROOT / "results" / ("train_" + tag + ".json")
    state = STORE / (tag + ".resume.pt")
    if dst.exists() or report.exists():
        raise FileExistsError(tag)
    torch.manual_seed(seed)
    parent = STORE / (parent_tag + ".pt")
    old = json.loads((ROOT / "results" / ("train_" + parent_tag + ".json")).read_text("utf8"))
    from .continual import digest

    if digest(parent) != old["sha256"]:
        raise ValueError("parent changed")
    from neural.tokenizer import PAD_ID
    from .model import load_bytebpe_tokenizer
    from .continual import grow_from
    from .native_isolation import audit_base
    from .native_train import groups_for
    from .adhara_lora import save_lora

    sequence, summary = wake_sleep_schedule(load_bytebpe_tokenizer(), archive, seed, wake=wake)
    print("schedule", {k: v for k, v in summary.items() if k != "fingerprint"}, flush=True)
    fw = FrozenAdhara(threads=threads).load()
    if fw.digest_before != old["base"]:
        raise ValueError("base changed")
    model = fw.model
    if any(
        len(row.tokens) > model.config.max_seq_len
        for b in sequence if b.kind not in ("weights", "links") for row in b.inputs
    ):
        raise ValueError("context capacity")
    params = grow_from(model, parent, rank, rank * 2)
    model.gradient_checkpointing = False
    model.eval()
    before = audit_base(fw)
    groups = groups_for(model)
    names = tuple(groups)
    opt = torch.optim.AdamW([dict(params=g, lr=rates[k]) for k, g in groups.items()], foreach=False)
    spec = dict(
        tag=tag, rank=rank, alpha=2 * rank, threads=threads,
        base=fw.digest_before, parent=parent.name, parent_sha256=old["sha256"],
        trainable=sum(p.numel() for p in params), modules=len(params) // 2,
        rates=rates, seed=seed, torch=str(torch.__version__), curriculum=summary,
        paper_method=dict(wake_sleep=True, lr_rewarm=warmup > 0, lr_redecay=True,
                          wake=wake, meta_reptile=meta_rate > 0, meta_every=meta_every,
                          meta_rate=meta_rate, warmup=warmup, lr_floor=floor),
        code=version(),
    )
    expected, spec = continuation(state, spec)
    trace, elapsed = recover(state, expected, params, opt, sequence)
    cursor = len(trace)
    if meta_rate > 0 and cursor % meta_every:
        raise ValueError("resume cursor is not an anchored checkpoint")
    anchor = anchor_params(params) if meta_rate > 0 else None
    print("training", tag, cursor, len(sequence), spec["trainable"],
          "anchored", meta_every if meta_rate > 0 else 0, flush=True)
    start = monotonic()
    for pos, batch in enumerate(sequence[cursor:], cursor + 1):
        set_lr(opt, names, rates, lr_multiplier(pos, len(sequence), warmup, floor))
        item = update(model, groups, opt, batch, PAD_ID, recall_loss)
        if meta_rate > 0 and pos % meta_every == 0:
            item["mer"] = dict(step=pos, rate=meta_rate, lr=opt.param_groups[-1]["lr"],
                               distance=reconcile(params, anchor, meta_rate))
            anchor = anchor_params(params)
        trace.append(item)
        seconds = elapsed + monotonic() - start
        if pos <= 3 or pos % 10 == 0 or "mer" in item:
            print("step", pos, "of", len(sequence), item["kind"], round(item["loss"], 5),
                  "lr", round(opt.param_groups[-1]["lr"], 10),
                  ("mer " + str(round(item["mer"]["distance"], 5)) if "mer" in item else ""),
                  "elapsed", round(seconds, 2), flush=True)
        if pos % interval == 0 or pos == len(sequence) or pos == stop:
            persist(state, spec, params, opt, trace, seconds)
        if pos == stop and pos < len(sequence):
            print("checkpoint", pos, audit_base(fw) == before, flush=True)
            return
    after = audit_base(fw)
    if before != after or version() != spec["code"] or digest(parent) != old["sha256"]:
        raise ValueError("behavior or frozen state changed during optimization")
    stats = dict(spec, metrics=summarize(trace), paper_diagnostics=meta_diagnostics(trace),
                 before=before, after=after,
                 resumed_at=cursor, elapsed=round(elapsed + monotonic() - start, 2),
                 scope="Offline public/consensus code consolidation with wake/sleep replay, LR rewarm/decay and periodic Reptile. Loss and parameter distances are training diagnostics, not language or independent-coding success.")
    tmp = dst.with_suffix(".export")
    save_lora(model, tmp, r=rank, alpha=2 * rank, meta=stats)
    tmp.replace(dst)
    write_once(report, (json.dumps(dict(stats, sha256=digest(dst)), indent=2, allow_nan=False) + "\n").encode())
    print("exported", tag, stats["elapsed"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--parent", default="studio304")
    parser.add_argument("--rank", type=int, default=400)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--interval", type=int, default=100)
    parser.add_argument("--stop", type=int, default=0)
    parser.add_argument("--seed", type=int, default=417293)
    parser.add_argument("--wake", type=int, default=24)
    parser.add_argument("--meta-every", type=int, default=100)
    parser.add_argument("--meta-rate", type=float, default=0.1)
    parser.add_argument("--warmup", type=float, default=0.05)
    parser.add_argument("--floor", type=float, default=0.05)
    args = parser.parse_args()
    train(args.tag, "code4", args.threads, args.rank, args.interval, args.stop, args.seed,
          parent_tag=args.parent, wake=args.wake, meta_every=args.meta_every,
          meta_rate=args.meta_rate, warmup=args.warmup, floor=args.floor)
