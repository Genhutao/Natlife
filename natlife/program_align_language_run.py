"""Freeze, evaluate and audit the shared language encoder on development suites only."""

from __future__ import annotations

import argparse

import torch

from . import program_align_run as protocol
from . import program_binder_run as base
from . import program_reason_composition as paired
from .continual import digest
from .program_actions_run import hashed
from .program_align_fit import PARENT, ROOT, manifest, path
from .program_align_language import Language, attach
from .program_align_language_fit import ARCHITECTURE, sources
from .program_align_lowmem import checkpoint
from .program_align_run import SUITES, artifacts, require
from .program_provenance import fingerprint
from .program_repair_run import FILES, setup, writer

BRANCHES = ("parent", "language")


def ancestry(tag):
    meta = base.load(path(tag, "_training.json", report=True))
    require(
        meta["architecture"] == ARCHITECTURE and meta["tag"] == tag,
        "invalid experiment",
    )
    require(meta["sha256"] == digest(path(tag, ".pt")), "changed language checkpoint")
    require(
        meta["origin"] == manifest()[0] and meta["sources"] == sources(),
        "teacher or code drift",
    )
    return meta


def networks(tag):
    meta = ancestry(tag)
    package = torch.load(path(tag, ".pt"), weights_only=True, map_location="cpu")
    require(set(package) == {"language", "report"}, "unexpected inference payload")
    require(
        {**package["report"], "sha256": meta["sha256"]} == meta,
        "changed training record",
    )
    module = Language()
    module.load_state_dict(package["language"])
    require(
        all(p.isfinite().all() for p in module.parameters()),
        "nonfinite language encoder",
    )
    require(
        sum(p.numel() for p in module.parameters()) == meta["trainable"],
        "parameter count",
    )
    reference = writer(PARENT)
    candidate = attach(writer(PARENT), module.eval())
    candidate.net.eval()
    return reference, candidate


def materials(tag, suite, texts, identity):
    meta = ancestry(tag)
    return {
        "tag": tag,
        "suite": suite,
        "queries": hashed(texts),
        "identity": identity,
        "branches": list(BRANCHES),
        "model": meta["sha256"],
        "training": digest(path(tag, "_training.json", report=True)),
        "course": meta["origin"]["course"],
        "sources": {
            name: digest(ROOT / name)
            for name in (
                *FILES,
                "program_align_run.py",
                "program_align_language_run.py",
            )
        },
    }


def generate(tag, texts):
    models = networks(tag)
    answers = {branch: [] for branch in BRANCHES}
    for i in range(0, len(texts), 32):
        checkpoint()
        batch = texts[i : i + 32]
        for net, name in zip(models, BRANCHES, strict=True):
            rows = net.generate(batch, mode="revision")
            for q, r in zip(batch, rows, strict=True):
                r["diag"]["encoder"] = name
                answers[name].append({"question_sha256": fingerprint(q), **r})
        print("generated", min(i + 32, len(texts)), "/", len(texts), flush=True)
    return answers


def verify(tag, suite, texts, identity, *, audit=False):
    seal, receipt, _ = artifacts(tag, suite)
    stamp = digest(seal)
    require(
        base.load(receipt)
        == {
            "seal": stamp,
            "suite": suite,
            "branches": list(BRANCHES),
        },
        "wrong seal receipt",
    )
    frozen = base.load(seal)
    require(
        frozen["manifest"] == materials(tag, suite, texts, identity),
        "generation manifest drift",
    )
    answers = frozen["answers"]
    require(list(answers) == list(BRANCHES), "unexpected branch")
    for branch, rows in answers.items():
        for text, row in zip(texts, rows, strict=True):
            require(
                set(row) == {"question_sha256", "answer", "diag"}
                and row["question_sha256"] == fingerprint(text)
                and row["diag"]["encoder"] == branch
                and row["diag"]["mode"] == "program_reason_revision",
                "submission drift",
            )
    if audit:
        require(
            answers == generate(tag, texts), "deterministic generation replay failed"
        )
    return stamp, frozen


def compare(views, groups):
    # Reuse the paired-gain accounting. Only the display labels differ.
    mapped = {"parent": views["parent"], "aligned": views["language"]}
    stats = protocol.compare(mapped, groups)
    for group in stats.values():
        group["statuses"]["language"] = group["statuses"].pop("aligned")
    return stats


def execute(tag, suite, stage):
    seal, receipt, report = artifacts(tag, suite)
    require(stage in ("seal", "judge", "audit"), "invalid stage")
    texts, items, identity, train = setup(PARENT, suite)
    if stage == "seal":
        if any(f.exists() for f in (seal, receipt, report)):
            raise FileExistsError("already sealed")
        before = materials(tag, suite, texts, identity)
        answers = generate(tag, texts)
        require(before == materials(tag, suite, texts, identity), "generation drift")
        stamp = base.once(seal, {"manifest": before, "answers": answers})
        base.once(receipt, {"seal": stamp, "suite": suite, "branches": list(BRANCHES)})
        print("sealed", suite, len(texts), stamp, flush=True)
        return
    audit = stage == "audit"
    if not audit and report.exists():
        raise FileExistsError("use audit")
    stamp, frozen = verify(tag, suite, texts, identity, audit=audit)
    if suite == "composition":
        problems = paired.problems(texts, items)
        groups = [item[3]["group"] for item in problems]
    else:
        problems = base.tests_after_seal(items)
        groups = [item.group for item in items]
    screen = base.TrainingScreen(train)
    budget = protocol.guard
    protocol.guard = checkpoint
    try:
        views, logs, vectors = protocol.isolated(
            tag, suite, stamp, frozen["answers"], problems, screen, audit
        )
    finally:
        protocol.guard = budget
    models = {
        name: paired.metrics(rows)
        if suite == "composition"
        else base.measure(items, rows, screen)
        for name, rows in views.items()
    }
    summary = {
        "protocol": "Frozen fix1 versus contextual language encoder in both passes. "
        "One precommitted answer per model. No selection or execution feedback.",
        "models": models,
        "changes": compare(views, groups),
        "judgments": logs,
        "vectors": vectors,
        "manifest": frozen["manifest"],
        "seal": stamp,
        "attempts": 1,
        "pyodide": "0.27.7",
        "complexity_checked": False,
    }
    require(
        verify(tag, suite, texts, identity)[0] == stamp, "seal changed during scoring"
    )
    if audit:
        require(base.load(report) == summary, "summary drift")
    else:
        base.once(report, summary)
    print(stage, suite, summary["changes"], flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--stage", choices=("seal", "judge", "audit"))
    p.add_argument("--suite", choices=SUITES)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print("free MiB", checkpoint(starting=True), flush=True)
    for stage in [args.stage] if args.stage else ("seal", "judge", "audit"):
        for suite in [args.suite] if args.suite else SUITES:
            seal, receipt, report = artifacts(args.tag, suite)
            if args.stage is None and (
                (stage == "seal" and seal.exists() and receipt.exists())
                or (stage == "judge" and report.exists())
            ):
                continue
            print(stage, suite, "free MiB", checkpoint(), flush=True)
            execute(args.tag, suite, stage)


if __name__ == "__main__":
    main()
