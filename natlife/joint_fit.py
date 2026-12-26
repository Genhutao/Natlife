"""Rank-elastic shared dialogue training with independent differentiable recall.

The archive is fixed before optimization. Each update has its own answer
denominator. A pair compares first divergent tokens before the gold response
reveals the changed entity. The active checkpoint is never modified.
"""

import argparse
import json
from collections import Counter
from time import monotonic

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .adhara_lora import save_lora
from .continual import digest, grow_from
from .joint_course import schedule
from .joint_scenes import ROOT, write_once
from .native_isolation import audit_base
from .native_train import episodic_loss, groups_for
from .scene_batch import objective, project

STORE = ROOT / "adapters"
BASE = ROOT.parent / "external" / "Adhara2" / "neural"
RATES = dict(write=0.00015, read=0.000015, general=0.000006)
SEED = 812263


def large_loss(model, row):
    """Recompute individual blocks and vocabulary chunks, never crop an answer."""
    if model.training or model.gradient_checkpointing or model.config.dropout != 0:
        raise ValueError("requires deterministic Adhara forward")
    device = next(model.parameters()).device
    ids = torch.tensor([row.tokens], device=device)
    columns = torch.tensor(row.columns, device=device)
    labels = torch.tensor(row.targets, device=device)
    weights = torch.tensor(
        [1 / (n * len(row.lengths)) for n in row.lengths for _ in range(n)], device=device
    )
    saved = []

    def gather(_, xs):
        saved.append(xs[0][0, columns])
        return (xs[0][:, :1],)

    def loss_chunk(h, y, w):
        return (F.cross_entropy(model.lm_head(h), y, reduction="none") * w).sum()

    model.train()
    model.gradient_checkpointing = True
    handle = model.lm_head.register_forward_pre_hook(gather)
    try:
        model(ids, use_live_memory=False)
    finally:
        handle.remove()
        model.gradient_checkpointing = False
        model.eval()
    if len(saved) != 1:
        raise ValueError("unexpected language head call count")
    parts = zip(saved[0].split(112), labels.split(112), weights.split(112), strict=True)
    return torch.stack([checkpoint(loss_chunk, h, y, w, use_reentrant=False) for h, y, w in parts]).sum()


def language(model, b, pad):
    if max(len(r.tokens) for r in b.inputs) > 640:
        if len(b.inputs) != 1 or b.contrast:
            raise ValueError("long conversations run alone")
        return large_loss(model, b.inputs[0])
    logits = project(model, b.inputs, pad)
    loss = objective(logits, b.inputs)
    if b.contrast:
        pos1, pos2, left, right = torch.tensor(b.contrast, device=logits.device).T
        good = torch.cat([logits[pos1, left], logits[pos2, right]])
        swapped = torch.cat([logits[pos1, right], logits[pos2, left]])
        loss = loss + 0.22 * F.softplus(0.5 + swapped - good).mean()
    return loss


def recall_loss(model, data, rival):
    """Retain each write's recurrent state but recompute block internals in backward."""
    if model.training or model.gradient_checkpointing or model.config.dropout != 0:
        raise ValueError("requires deterministic Adhara forward")
    model.train()
    model.gradient_checkpointing = True
    try:
        return episodic_loss(model, data, rival)
    finally:
        model.gradient_checkpointing = False
        model.eval()


# Only the previous deterministic writer can cross this storage-only transition.
# Every other source, the base, curriculum, hyperparameters and optimizer still
# have to match. No checkpoint or manifest is rewritten in place.
DIRECT_WRITER = "ebcf478e982999909ac9909f515f22e4a354a2e3cde30f0b0fdf0e8ff6fb00c5"


def continuation(state, spec):
    """Return the exact expected input spec and the next checkpoint's provenance."""
    planned = dict(spec, recall_recompute_from=0)
    if not state.exists():
        return planned, planned
    saved = torch.load(state, weights_only=True, map_location="cpu", mmap=True)
    cursor = len(saved["trace"])
    older = saved["spec"]
    if "recall_recompute_from" in older:
        pos = older["recall_recompute_from"]
        if type(pos) is not int or not 0 <= pos <= cursor:
            raise ValueError("invalid recomputation boundary")
        planned["recall_recompute_from"] = pos
        if pos:
            planned["direct_writer"] = DIRECT_WRITER
        return planned, planned
    old_code = dict(spec["code"])
    old_code["natlife/joint_fit.py"] = DIRECT_WRITER
    expected = dict(spec, code=old_code)
    if older != expected:
        raise ValueError("unsupported direct writer or changed curriculum")
    return expected, dict(spec, recall_recompute_from=cursor, direct_writer=DIRECT_WRITER)


def update(model, groups, opt, b, pad, episode_objective=recall_loss):
    opt.zero_grad(set_to_none=True)
    margins = []
    if b.kind in ("weights", "links"):
        if len(b.inputs) != 2 or b.inputs[0][1] != b.inputs[1][1] or b.inputs[0][0] == b.inputs[1][0]:
            raise ValueError("not a controlled experience intervention")
        value = 0.0
        for i, item in enumerate(b.inputs):
            loss, margin = episode_objective(model, item, b.inputs[1 - i][2])
            value += float(loss.detach()) * 0.5
            (loss * 0.5).backward()
            margins.append(margin)
            del loss
    else:
        loss = language(model, b, pad)
        value = float(loss.detach())
        loss.backward()
        del loss
    norms = {
        key: float(torch.nn.utils.clip_grad_norm_(g, 1.0, error_if_nonfinite=True))
        for key, g in groups.items()
    }
    if not all(map(lambda x: abs(x) < float("inf"), [value, *margins])):
        raise ValueError("nonfinite training score")
    opt.step()
    return dict(kind=b.kind, loss=value, norms=norms, margins=margins)


def hashes():
    src = [
        ROOT / x
        for x in (
            "joint_fit.py",
            "joint_course.py",
            "joint_scenes.py",
            "native_train.py",
            "native_encounter.py",
            "scene_batch.py",
            "continual.py",
            "adhara_lora.py",
            "native_isolation.py",
            "choice_lesson.py",
            "distill.py",
            "reading_train.py",
        )
    ]
    src += [BASE / "model.py", BASE / "memory_layer.py", BASE / "tokenizer.py"]
    return {p.relative_to(ROOT.parent).as_posix(): digest(p) for p in src}


def recover(state, spec, params, opt, sequence):
    if not state.exists():
        return [], 0.0
    saved = torch.load(state, weights_only=True, map_location="cpu", mmap=True)
    if saved["spec"] != spec:
        raise ValueError("incompatible curriculum, source, weights or hyperparameters")
    trace = saved["trace"]
    if not 0 < len(trace) <= len(sequence) or [e["kind"] for e in trace] != [
        b.kind for b in sequence[: len(trace)]
    ]:
        raise ValueError("cursor mismatch")
    with torch.no_grad():
        for p, value in zip(params, saved["factors"], strict=True):
            if p.shape != value.shape or p.dtype != value.dtype:
                raise ValueError("factor drift")
            p.copy_(value)
    # Copy optimizer states off the memory map so a subsequent save can
    # atomically replace the old file on Windows.
    optimizer = saved["optimizer"]
    for group in optimizer["state"].values():
        for k, t in group.items():
            if torch.is_tensor(t):
                group[k] = t.clone()
    opt.load_state_dict(optimizer)
    torch.set_rng_state(saved["rng"])
    return trace, saved["elapsed"]


def persist(state, spec, params, opt, trace, elapsed):
    tmp = state.with_suffix(".pending")
    torch.save(
        dict(
            spec=spec,
            optimizer=opt.state_dict(),
            factors=[p.detach() for p in params],
            rng=torch.get_rng_state(),
            trace=trace,
            elapsed=elapsed,
        ),
        tmp,
    )
    tmp.replace(state)


def summarize(trace):
    stats = {}
    for k, n in Counter(r["kind"] for r in trace).items():
        v = [r for r in trace if r["kind"] == k]
        margins = [min(x["margins"]) > 0 for x in v if x["margins"]]
        stats[k] = dict(
            steps=n,
            loss=sum(x["loss"] for x in v) / n,
            write_updates=sum(x["norms"]["write"] > 0 for x in v),
            two_positive_margins=sum(margins),
            pairs=len(margins),
        )
    return stats


def train(
    tag,
    archive,
    threads,
    rank,
    interval,
    stop,
    seed,
    *,
    parent_tag="studio192",
    course=schedule,
    extra_sources=(),
    rates=None,
    episode_objective=recall_loss,
):
    """Use one trainer for both fixed-cohort and broader curriculum runs."""
    if not parent_tag.isalnum():
        raise ValueError("parent")
    rates = RATES if rates is None else rates

    def version():
        extra = {"natlife/" + p: digest(ROOT / p) for p in extra_sources}
        return dict(hashes(), **extra)

    from fusion.frozen import FrozenAdhara

    if not tag.isalnum() or min(threads, interval) < 1 or rank < 192 or stop < 0:
        raise ValueError("training options")
    dst = STORE / (tag + ".pt")
    report = ROOT / "results" / ("train_" + tag + ".json")
    state = STORE / (tag + ".resume.pt")
    if dst.exists() or report.exists():
        raise FileExistsError(tag)
    torch.manual_seed(seed)
    parent = STORE / (parent_tag + ".pt")
    old = json.loads((ROOT / "results" / ("train_" + parent_tag + ".json")).read_text("utf8"))
    if digest(parent) != old["sha256"]:
        raise ValueError("parent changed")
    from neural.tokenizer import PAD_ID

    from .model import load_bytebpe_tokenizer

    sequence, summary = course(load_bytebpe_tokenizer(), archive, seed)
    print("schedule", summary, flush=True)
    fw = FrozenAdhara(threads=threads).load()
    if fw.digest_before != old["base"]:
        raise ValueError("base changed")
    model = fw.model
    if any(
        len(row.tokens) > model.config.max_seq_len
        for b in sequence
        if b.kind not in ("weights", "links")
        for row in b.inputs
    ):
        raise ValueError("context capacity")
    params = grow_from(model, parent, rank, rank * 2)
    model.gradient_checkpointing = False
    model.eval()
    before = audit_base(fw)
    groups = groups_for(model)
    opt = torch.optim.AdamW([dict(params=g, lr=rates[k]) for k, g in groups.items()], foreach=False)
    spec = dict(
        tag=tag,
        rank=rank,
        alpha=2 * rank,
        threads=threads,
        base=fw.digest_before,
        parent=parent.name,
        parent_sha256=old["sha256"],
        trainable=sum(p.numel() for p in params),
        modules=len(params) // 2,
        rates=rates,
        seed=seed,
        torch=str(torch.__version__),
        curriculum=summary,
        code=version(),
    )
    if episode_objective is not recall_loss:
        spec["episode_objective"] = episode_objective.__qualname__
    expected, spec = continuation(state, spec)
    trace, elapsed = recover(state, expected, params, opt, sequence)
    cursor = len(trace)
    print("training", tag, cursor, len(sequence), spec["trainable"], flush=True)
    start = monotonic()
    for pos, b in enumerate(sequence[cursor:], cursor + 1):
        item = update(model, groups, opt, b, PAD_ID, episode_objective)
        trace.append(item)
        seconds = elapsed + monotonic() - start
        if pos <= 3 or pos % 10 == 0:
            print(
                "step",
                pos,
                "of",
                len(sequence),
                item["kind"],
                round(item["loss"], 5),
                "elapsed",
                round(seconds, 2),
                flush=True,
            )
        if pos % interval == 0 or pos == len(sequence) or pos == stop:
            persist(state, spec, params, opt, trace, seconds)
        if pos == stop and pos < len(sequence):
            print("checkpoint", pos, audit_base(fw) == before, flush=True)
            return
    after = audit_base(fw)
    if before != after or version() != spec["code"] or digest(parent) != old["sha256"]:
        raise ValueError("behavior or frozen state changed during optimization")
    stats = dict(
        spec,
        metrics=summarize(trace),
        before=before,
        after=after,
        resumed_at=cursor,
        elapsed=round(elapsed + monotonic() - start, 2),
        scope="Offline language, selected events and differentiated temporary writes. Margins and losses are training diagnostics. The active chat service is unchanged.",
    )
    tmp = dst.with_suffix(".export")
    save_lora(model, tmp, r=rank, alpha=2 * rank, meta=stats)
    tmp.replace(dst)
    write_once(
        report, (json.dumps(dict(stats, sha256=digest(dst)), indent=2, allow_nan=False) + "\n").encode()
    )
    print("exported", tag, stats["elapsed"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--tag", required=True)
    cli.add_argument("--archive", default="initial82")
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--rank", type=int, default=208)
    cli.add_argument("--interval", type=int, default=95)
    cli.add_argument("--stop", type=int, default=0)
    cli.add_argument("--seed", type=int, default=SEED)
    train(**vars(cli.parse_args()))
