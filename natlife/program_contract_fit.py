"""Train only the stateful controller on the existing verified fit split.

python -B -m natlife.program_contract_fit a --epochs 16 --batch 24 --threads 2
"""

from __future__ import annotations

import argparse
import re
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .continual import digest
from .induction_eval import commit
from .order_concepts import chunks
from .program_binder import pad
from .program_binder_fit import (
    RESULTS,
    ROOT,
    STORE,
    get_data,
    metadata,
    peak_mb,
    save_new,
    teaching,
)
from .program_contract import N_TYPES, ContractBinder, masked_cost
from .program_contract_labels import batches, course
from .program_shape_fit import fit_signatures
from .program_shape_fit import sources as inherited
from .program_shape_run import provenance as parent

SEED = 501697
EXTRA = (
    "program_contract.py",
    "program_contract_labels.py",
    "program_contract_state.py",
    "program_contract_fit.py",
    "program_shape_run.py",
)


def sources():
    return {**inherited(), **{f: digest(ROOT / f) for f in EXTRA}}


def path(tag, suffix, folder=STORE):
    if not re.fullmatch("[a-z][a-z0-9_]{0,15}", tag):
        raise ValueError("short run name required")
    return folder / f"program_contract_{tag}{suffix}"


def initialize(data, stamp):
    model, report, saved = parent("a")
    if saved["manifest"] != data["manifest"] or saved["data_digest"] != stamp:
        raise ValueError("parent course drift")
    spec = torch.load(model, map_location="cpu", weights_only=True)
    if dict(**spec.pop("report"), sha256=digest(model)) != saved:
        raise ValueError("parent metadata changed")
    weights = spec.pop("weights")
    if spec != data["spec"]:
        raise ValueError("parent vocabulary drift")
    net = ContractBinder(spec, saved["factor_widths"])
    net.initialize(weights)
    return (
        net,
        saved["factor_widths"],
        {"weights": digest(model), "report": digest(report)},
    )


def warmup(net, data, supervision, epochs, rng):
    labels, _, rewrites, _ = supervision
    reader = net.controller.reader
    opt = torch.optim.AdamW(
        reader.parameters(), lr=0.0012, weight_decay=0.003, foreach=False
    )
    xs = []
    ids = []
    for options, _, _, _, i in data["rows"]:
        for form in options + [rewrites[i]]:
            if form is not None:
                xs.append(form[:, 0])
                ids.append(i)
    truth = labels[ids]
    for epoch in range(1, epochs + 1):
        t0 = monotonic()
        cost = 0
        stats = torch.zeros(3, dtype=torch.long)
        for indices in chunks(xs, rng, 96):
            x = pad([xs[j] for j in indices])
            y = truth[indices]
            arity, values = reader(x)
            types = values.reshape(len(indices), -1, N_TYPES)
            loss = masked_cost(types, y[:, 1:]) + 0.45 * F.cross_entropy(arity, y[:, 0])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                reader.parameters(), 1, error_if_nonfinite=True
            )
            opt.step()
            cost += float(loss.detach()) * len(indices)
            with torch.no_grad():
                stats += torch.stack(
                    (
                        arity.argmax(-1).eq(y[:, 0]).sum(),
                        types.argmax(-1).eq(y[:, 1:]).sum(),
                        y[:, 1:].ge(0).sum(),
                    )
                )
        arity_hits, correct, known = stats.tolist()
        yield {
            "stage": "reader",
            "epoch": epoch,
            "questions": len(xs),
            "arity_correct": arity_hits,
            "type_correct": correct,
            "type_known": known,
            "loss": round(cost / len(xs), 6),
            "seconds": round(monotonic() - t0, 2),
        }


def joint(net, data, supervision, epochs, batch, rng):
    other = [
        p for k, p in net.controller.named_parameters() if not k.startswith("reader.")
    ]
    opt = torch.optim.AdamW(
        [
            {"params": other, "lr": 0.003},
            {"params": net.controller.reader.parameters(), "lr": 0.00055},
        ],
        weight_decay=0.004,
        foreach=False,
    )
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0001)
    for epoch in range(1, epochs + 1):
        stats = torch.zeros(8, dtype=torch.long)
        cost = steps = noise = 0
        t0 = monotonic()
        for inputs, changed in batches(data, supervision, batch, rng, epoch, epochs):
            loss, hits = net.supervised(*inputs)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if epoch == 1 and not steps:
                failed = [
                    k
                    for k, p in net.named_parameters()
                    if (p.grad is not None) != k.startswith("controller.")
                ]
                if failed:
                    raise ValueError(f"unexpected gradients: {failed}")
            torch.nn.utils.clip_grad_norm_(
                net.controller.parameters(), 1, error_if_nonfinite=True
            )
            opt.step()
            stats += hits
            cost += float(loss.detach())
            steps += 1
            noise += changed
        lr.step()
        positions, correct, forks, forks_correct, known, type_correct, chosen, read = (
            stats.tolist()
        )
        yield {
            "stage": "joint",
            "epoch": epoch,
            "questions": len(data["rows"]),
            "positions": positions,
            "correct": correct,
            "forks": forks,
            "forks_correct": forks_correct,
            "type_known": known,
            "type_correct": type_correct,
            "read_arity": read,
            "chosen_arity": chosen,
            "noisy_prefixes": noise,
            "loss": round(cost / steps, 6),
            "seconds": round(monotonic() - t0, 2),
        }


def fit(tag, epochs, warmup_epochs, batch, threads, seed):
    if epochs <= 0 or batch < 1 or warmup_epochs < 0:
        raise ValueError("invalid training dimensions")
    target, log, report = (
        path(tag, ".pt"),
        path(tag, "_epochs.json"),
        path(tag, "_training.json", RESULTS),
    )
    if any(p.exists() for p in (target, log, report)):
        raise FileExistsError("run already started")
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    rng = Random(seed)
    start = monotonic()
    extra = sources()
    data, stamp = get_data()
    net, widths, origin = initialize(data, stamp)
    train, info, _ = teaching()
    del _
    if info != data["manifest"]:
        raise ValueError("fit drift")
    supervision, labels = course(train, data, fit_signatures(train))
    del train
    net.train()
    count = sum(p.numel() for p in net.parameters())
    updated = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(
        "prepared",
        labels,
        "parameters",
        count,
        "trainable",
        updated,
        "peak",
        peak_mb(),
        flush=True,
    )
    history = []
    for stage in (
        warmup(net, data, supervision, warmup_epochs, rng),
        joint(net, data, supervision, epochs, batch, rng),
    ):
        for record in stage:
            history.append(
                dict(**record, elapsed=round(monotonic() - start, 2), peak_mb=peak_mb())
            )
            commit(log, history)
            print(history[-1], flush=True)
    model, parent_report, _ = parent("a")
    if (
        extra != sources()
        or metadata() != info["sources"]
        or origin != {"weights": digest(model), "report": digest(parent_report)}
    ):
        raise ValueError("source drift")
    if not all(p.isfinite().all() for p in net.parameters()):
        raise ValueError("nonfinite model")
    description = {
        "architecture": "contract",
        "tag": tag,
        "seed": seed,
        "epochs": epochs,
        "warmup_epochs": warmup_epochs,
        "batch": batch,
        "cpu_threads": threads,
        "torch": str(torch.__version__),
        "parent": origin,
        "manifest": info,
        "data_digest": stamp,
        "training": data["stats"],
        "labels": labels,
        "parameters": count,
        "gradient_connected": updated,
        "fixed_parameters": count - updated,
        "steps": history,
        "factor_widths": widths,
        "extra_sources": extra,
        "peak_mb": peak_mb(),
    }
    save_new(dict(**data["spec"], weights=net.state_dict(), report=description), target)
    commit(report, dict(**description, sha256=digest(target)))
    print("trained", report.name, digest(target), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("tag")
    cli.add_argument("--warmup", type=int, dest="warmup_epochs", default=3)
    cli.add_argument("--epochs", type=int, default=16)
    cli.add_argument("--batch", type=int, default=24)
    cli.add_argument("--seed", type=int, default=SEED)
    cli.add_argument("--threads", type=int, choices=(1, 2, 3), default=2)
    fit(**vars(cli.parse_args()))
