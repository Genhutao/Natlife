"""CPU-only shape pretraining and joint AST learning on the existing fit partition.

Example: python -m natlife.program_shape_fit a --warmup 6 --epochs 12 --threads 2
A verified local program_binder_b checkpoint and its original course are required.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from random import Random
from time import monotonic

import torch

from .continual import digest
from .induction_eval import commit
from .order_concepts import chunks
from .order_course import corpus
from .program_actions import Invalid
from .program_actions_run import hashed
from .program_binder import pad, trace
from .program_binder_fit import (
    RESULTS,
    ROOT,
    STORE,
    get_data,
    metadata,
    peak_mb,
    save_new,
    stream,
    teaching,
)
from .program_binder_fit import path as parent_path
from .program_shape import ShapeBinder, positive_weights, shape_loss
from .program_shape_labels import FIELDS, abstract
from .typed_actions import INT, signature_examples, signature_syntax
from .typed_actions_course import family_examples

EXTRA = (
    "program_shape.py",
    "program_shape_fit.py",
    "program_shape_labels.py",
    "program_binder_factors.py",
    "program_binder_reader.py",
    "typed_actions.py",
    "graph_lessons.py",
    "structured_lessons.py",
    "sequence_curriculum.py",
    "compositional_stage_course.py",
    "compositional_trajectory_windows.py",
    "construct_flow.py",
)
SEED = 674183


def path(tag, suffix, folder=STORE):
    if not re.fullmatch("[a-z][a-z0-9_]{0,19}", tag):
        raise ValueError("expected a short run label")
    return folder / f"program_shape_{tag}{suffix}"


def sources():
    return {name: digest(ROOT / name) for name in EXTRA}


def fit_signatures(train):
    """Only fit-side I/O witnesses or fit-side typed input specifications."""
    observed = {}
    historical = [row for row in train if row[2] != "ordered"]
    for src, examples in family_examples(historical):
        rows = list(examples)
        if rows:
            observed[src] = (signature_examples(rows), "io")
    ordered = dict(corpus()[0])
    for q, src, family in train:
        if family != "ordered":
            continue
        plan = ordered[q]
        item = ("tuple", INT, INT, INT) if plan.view == "schedule" else INT
        signature = (("list", item), *((INT,) * (plan.arity - 1))), INT
        if observed.setdefault(src, (signature, "declared")) != (signature, "declared"):
            raise ValueError("ambiguous course signature")
    return observed


def align(train, data, signatures):
    """Replay the canonicalization order; reject a mislabeled or displaced cache row."""
    symbols = data["spec"]["symbols"]
    seen = {}
    labels = []
    support = Counter()
    for source in dict.fromkeys(s for _, s, _ in train):
        try:
            canonical, events, _ = trace(source)
        except Invalid:
            support["skipped"] += 1
            continue
        if source in signatures:
            sig, method = signatures[source]
        else:
            sig, method = signature_syntax(canonical), "syntax"
        bits = abstract(canonical, sig)
        if canonical in seen:
            # A conflicting alias is not independent evidence. Suppress the ambiguous bit.
            prior = labels[seen[canonical]]
            labels[seen[canonical]] = [
                p if p == v else -1 for p, v in zip(prior, bits, strict=True)
            ]
            support["aliases"] += 1
            continue
        i = len(labels)
        seen[canonical] = i
        _, _, targets, _, index = data["rows"][i]
        if index != i or [symbols[j] for j in targets.tolist()] != [
            a for _, _, a in events
        ]:
            raise ValueError("shape labels do not match cached action sequence")
        labels.append(bits)
        support[method] += 1
    if len(labels) != len(data["rows"]) or not labels:
        raise ValueError("different canonical program count")
    truth = torch.tensor(labels, dtype=torch.float32)
    stats = {
        "methods": dict(support),
        "fields": len(FIELDS),
        "field_digest": hashed(FIELDS),
        "active_columns": int(truth.gt(0).any(0).sum()),
        "known": int(truth.ge(0).sum()),
        "supervision": hashed(labels),
    }
    return truth, stats


def initialize(data, stamp):
    parent = parent_path("b", ".pt")
    report = parent_path("b_training", ".json", RESULTS)
    package = torch.load(parent, weights_only=True, map_location="cpu")
    info = package.pop("report")
    if json.loads(report.read_text(encoding="utf8")) != dict(
        **info, sha256=digest(parent)
    ):
        raise ValueError("parent training report mismatch")
    if (
        info["architecture"] != "factored"
        or info["tag"] != "b"
        or info["manifest"] != data["manifest"]
    ):
        raise ValueError("unexpected parent or split")
    if info["data_digest"] != stamp or any(
        digest(ROOT / f) != h for f, h in info["extra_sources"].items()
    ):
        raise ValueError("parent course or source drift")
    weights = package.pop("weights")
    if package != data["spec"]:
        raise ValueError("different parent grammar or vocabulary")
    model = ShapeBinder(package, info["factor_widths"])
    model.initialize_parent(weights)
    return model, info["factor_widths"], digest(parent)


def warmup(reader, data, truth, positive, epochs, rng):
    xs, ids = [], []
    for forms, _, _, _, index in data["rows"]:
        # Include every surface, giving sparsely paraphrased programs a few extra views.
        for form in forms + rng.choices(forms, k=max(0, 5 - len(forms))):
            xs.append(form[:, 0])
            ids.append(index)
    indices = torch.tensor(ids)
    opt = torch.optim.AdamW(
        reader.parameters(), lr=0.003, weight_decay=0.004, foreach=False
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, max(1, epochs), eta_min=0.00025
    )
    for epoch in range(1, epochs + 1):
        start, cost = monotonic(), 0
        tp = fp = fn = 0
        for batch_ids in chunks(xs, rng, 128):
            x = pad([xs[i] for i in batch_ids])
            x.masked_fill_(
                (torch.rand(x.shape) < rng.choice((0.0, 0.01, 0.025))) & x.ne(0), 1
            )
            labels = truth[indices[batch_ids]]
            estimates = torch.cat(reader(x), dim=-1)
            loss = shape_loss(estimates, labels, positive)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                reader.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            cost += float(loss.detach()) * len(batch_ids)
            with torch.no_grad():
                yes = estimates.gt(0)
                tp += int((yes & labels.eq(1)).sum())
                fp += int((yes & labels.eq(0)).sum())
                fn += int((~yes & labels.eq(1)).sum())
        schedule.step()
        yield {
            "stage": "reader",
            "epoch": epoch,
            "views": len(xs),
            "train_micro_f1": round(2 * tp / max(1, 2 * tp + fp + fn), 6),
            "loss": round(cost / len(xs), 6),
            "seconds": round(monotonic() - start, 2),
        }


def joint(model, data, truth, positive, epochs, batch, rng):
    augmented = dict(data, labels=torch.cat((data["labels"], truth), dim=1))
    parent, head, reader = [], [], []
    for key, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if key.startswith("shape.reader."):
            reader.append(param)
        elif key.startswith("shape."):
            head.append(param)
        else:
            parent.append(param)
    opt = torch.optim.AdamW(
        [
            {"params": parent, "lr": 0.00038},
            {"params": head, "lr": 0.003},
            {"params": reader, "lr": 0.00065},
        ],
        weight_decay=0.004,
        foreach=False,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00008)
    for epoch in range(1, epochs + 1):
        start = monotonic()
        scores = torch.zeros(4, dtype=torch.long)
        cost = shape_cost = steps = 0
        for args in stream(augmented, rng, batch, epoch, epochs):
            opt.zero_grad(set_to_none=True)
            loss, metrics, structural = model.joint_loss(*args, positive=positive)
            loss.backward()
            if epoch == 1 and steps == 0:
                missing = [
                    k
                    for k, p in model.named_parameters()
                    if p.requires_grad and p.grad is None
                ]
                if missing or any(
                    p.grad is not None for p in model.reader.parameters()
                ):
                    raise ValueError(f"unexpected gradient coverage {missing}")
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            steps += 1
            cost += float(loss.detach())
            shape_cost += float(structural)
            scores += metrics
        schedule.step()
        hit, total, branch, forks = scores.tolist()
        yield {
            "stage": "joint",
            "epoch": epoch,
            "correct": hit,
            "positions": total,
            "divergence_correct": branch,
            "divergences": forks,
            "accuracy": round(hit / total, 6),
            "branch_accuracy": round(branch / max(1, forks), 6),
            "loss": round(cost / steps, 6),
            "shape_loss": round(shape_cost / steps, 6),
            "seconds": round(monotonic() - start, 2),
        }


def fit(tag, warmup_epochs, epochs, batch, threads, seed):
    if min(epochs, batch, threads) < 1 or warmup_epochs < 0:
        raise ValueError("positive training dimensions required")
    target, log, report = (
        path(tag, ".pt"),
        path(tag, "_epochs.json"),
        path(tag, "_training.json", RESULTS),
    )
    if any(p.exists() for p in (target, log, report)):
        raise FileExistsError("run label already started")
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    rng = Random(seed)
    start = monotonic()
    extra = sources()
    data, stamp = get_data()
    model, widths, parent = initialize(data, stamp)
    train, manifest, _ = teaching()
    del _
    if manifest != data["manifest"]:
        raise ValueError("unexpected fit partition")
    truth, stats = align(train, data, fit_signatures(train))
    del train
    positive = positive_weights(truth)
    model.train()
    count = sum(p.numel() for p in model.parameters())
    updated = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        "shape labels",
        stats,
        "parameters",
        count,
        "trainable",
        updated,
        "setup seconds",
        round(monotonic() - start, 1),
        flush=True,
    )
    history = []
    for stage in (
        warmup(model.shape.reader, data, truth, positive, warmup_epochs, rng),
        joint(model, data, truth, positive, epochs, batch, rng),
    ):
        for row in stage:
            history.append(
                dict(**row, elapsed=round(monotonic() - start, 2), peak_mb=peak_mb())
            )
            commit(log, history)
            print(history[-1], flush=True)
    if (
        sources() != extra
        or metadata() != manifest["sources"]
        or digest(parent_path("b", ".pt")) != parent
    ):
        raise ValueError("training sources changed")
    if not all(p.isfinite().all() for p in model.parameters()):
        raise ValueError("nonfinite weights")
    description = {
        "architecture": "shape",
        "tag": tag,
        "seed": seed,
        "warmup_epochs": warmup_epochs,
        "epochs": epochs,
        "batch": batch,
        "cpu_threads": threads,
        "torch": str(torch.__version__),
        "parent": parent,
        "data_digest": stamp,
        "training": data["stats"],
        "manifest": manifest,
        "parameters": count,
        "gradient_connected": updated,
        "fixed_parameters": count - updated,
        "shape": stats,
        "steps": history,
        "factor_widths": widths,
        "extra_sources": extra,
        "peak_mb": peak_mb(),
    }
    save_new(
        dict(**data["spec"], weights=model.state_dict(), report=description), target
    )
    commit(report, dict(**description, sha256=digest(target)))
    print("trained", report.name, digest(target), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--warmup", type=int, dest="warmup_epochs", default=6)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--threads", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--batch", type=int, default=40)
    parser.add_argument("--seed", type=int, default=SEED)
    fit(**vars(parser.parse_args()))
