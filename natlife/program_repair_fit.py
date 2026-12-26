"""Rehearse supervised signatures and actual out-of-family errors using only prior training material."""

from __future__ import annotations

import argparse
import json
from random import Random
from time import monotonic

import torch

from . import program_shadow as inner
from .continual import digest
from .induction_eval import commit
from .program_actions_run import hashed
from .program_binder_fit import RESULTS, ROOT, peak_mb, save_new
from .program_reason_fit import memory, path
from .program_rephrase_course import training
from .program_rephrase_run import provenance

FILES = (
    "program_repair.py",
    "program_repair_data.py",
    "program_repair_fit.py",
    "program_usage_signatures.py",
    "program_contract_labels.py",
    "program_contract_state.py",
    "program_shape_labels.py",
    "typed_actions.py",
    "typed_actions_course.py",
    "program_rephrase_run.py",
    "algorithm_lessons.py",
    "range_lessons.py",
    "network_lessons.py",
    "language_lessons.py",
    "contest_practice.py",
    "technique_practice.py",
)


def sources():
    return {**inner.sources(), **{k: digest(ROOT / k) for k in FILES}}


def receipts(tag):
    return [
        {
            key: digest(file)
            for key, file in zip(("model", "drafts", "report"), inner.locations(tag, i), strict=True)
        }
        for i in range(inner.FOLDS)
    ]


def drafts(tag, train, info):
    frozen = receipts(tag)
    folds, codes = inner.partitions(train)
    result = {}
    for i in range(inner.FOLDS):
        fit, questions = inner.split(folds, codes, i)
        model, predictions, report = inner.locations(tag, i)
        audit = json.loads(report.read_text("utf8"))
        if audit["model"] != frozen[i]["model"] or audit["drafts"] != frozen[i]["drafts"]:
            raise ValueError("changed shadow evidence")
        expected = inner.prepare(tag, i, info, fit, questions, 18, 71042)
        package = inner.load_info(expected, model)
        answers = json.loads(predictions.read_text("utf8"))
        check = dict(
            **expected,
            model=digest(model),
            drafts=digest(predictions),
            counts=inner.inspect(answers, questions),
            steps=package["history"],
            labels=package["stats"],
        )
        if audit != check:
            raise ValueError("shadow training data drift")
        del package
        for (code, q), row in zip(questions.items(), answers, strict=True):
            key = hashed(code)
            if key in result:
                raise ValueError("duplicate training program between folds")
            result[key] = (q, row["answer"])
    if frozen != receipts(tag):
        raise ValueError("shadow evidence changed during reading")
    if len(result) != len({canonical for canonical in codes.values() if canonical is not None}):
        raise ValueError("incomplete disjoint drafts")
    return result, frozen


def fit(tag, epochs, batch, seed, shadow):
    from .program_repair import Repairer, optimize
    from .program_repair_data import compile_course

    if min(epochs, batch) < 1:
        raise ValueError("positive dimensions required")
    dest, log, report = path(tag, ".pt"), path(tag, "_epochs.json"), path(tag, "_training.json", RESULTS)
    if any(f.exists() for f in (dest, log, report)):
        raise FileExistsError(tag)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    start = monotonic()
    source = sources()
    model, record, saved = provenance("syn1")
    package = torch.load(model, map_location="cpu", weights_only=True)
    if dict(**package.pop("report"), sha256=digest(model)) != saved:
        raise ValueError("stale parent")
    train, info = training(inner.SEED, inner.COPIES)
    if saved["manifest"] != info:
        raise ValueError("split changed")
    predictions, certificates = drafts(shadow, train, info)
    data = compile_course(train, info, predictions)
    del predictions
    del train
    for key in ("programs", "positions", "semantic_digest", "positives"):
        if data["stats"][key] != saved["training"][key]:
            raise ValueError("labels changed")
    widths = saved["factor_widths"]
    net = Repairer(data["spec"], widths, data["stats"]["semantic_count"])
    shared = net.initialize_parent(package)
    del package
    params = sum(p.numel() for p in net.parameters())
    active = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print("prepared", data["stats"], "shared", shared, "commit", memory(), flush=True)
    history = []
    for row in optimize(net, data, Random(seed), epochs, batch, False):
        history.append(dict(**row, elapsed=round(monotonic() - start, 2)))
        commit(log, history)
        print(history[-1], flush=True)
    if (
        certificates != receipts(shadow)
        or source != sources()
        or not all(p.isfinite().all() for p in net.parameters())
    ):
        raise ValueError("nonfinite or source drift")
    if provenance("syn1")[2] != saved:
        raise ValueError("parent drift")
    description = dict(
        architecture="repair",
        shadow=dict(tag=shadow, receipts=certificates),
        tag=tag,
        seed=seed,
        epochs=epochs,
        batch=batch,
        cpu_threads=1,
        torch=str(torch.__version__),
        parent={"model": saved["sha256"], "report": digest(record), "shared_terms": shared},
        manifest=info,
        training=data["stats"],
        parameters=params,
        gradient_connected=active,
        fixed_parameters=params - active,
        steps=history,
        factor_widths=widths,
        sources=source,
        peak_mb=peak_mb(),
        peak_commit_mb=memory(),
    )
    save_new(dict(**data["spec"], weights=net.state_dict(), report=description), dest)
    commit(report, dict(**description, sha256=digest(dest)))
    print("trained", report.name, digest(dest), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("tag")
    cli.add_argument("--epochs", type=int, default=16)
    cli.add_argument("--batch", type=int, default=12)
    cli.add_argument("--seed", type=int, default=311529)
    cli.add_argument("--shadow", default="inner1")
    fit(**vars(cli.parse_args()))
