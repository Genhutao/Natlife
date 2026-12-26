"""Seal, execute and replay the learned repair experiment. One submission per view."""

from __future__ import annotations

import argparse

import torch

from . import program_binder_run as base
from . import program_reason_composition as paired
from . import program_reason_run as run
from .continual import digest
from .program_actions_run import hashed
from .program_binder_fit import RESULTS, ROOT
from .program_provenance import fingerprint
from .program_reason import VARIANTS
from .program_reason_fit import path
from .program_repair import RepairWriter
from .program_repair_fit import receipts, sources
from .program_rephrase_course import training
from .program_rephrase_run import provenance as previous
from .program_shadow import SEED

SUITES = ("challenge", "composition", "development")
FILES = ("program_repair_run.py", "program_reason_composition.py", *base.FILES, *run.FILES)


def provenance(tag):
    model, report = path(tag, ".pt"), path(tag, "_training.json", RESULTS)
    meta = base.load(report)
    base.check(meta["tag"] == tag and meta["architecture"] == "repair", "unexpected writer")
    base.check(
        meta["sources"] == sources() and digest(model) == meta["sha256"], "training provenance drift"
    )
    _, record, prior = previous("syn1")
    base.check(meta["shadow"]["receipts"] == receipts(meta["shadow"]["tag"]), "shadow evidence drift")
    base.check(
        meta["parent"]["model"] == prior["sha256"] and meta["parent"]["report"] == digest(record),
        "prior changed",
    )
    return model, report, meta


def writer(tag):
    model, _, meta = provenance(tag)
    p = torch.load(model, map_location="cpu", weights_only=True)
    base.check(dict(**p.pop("report"), sha256=digest(model)) == meta, "model metadata drift")
    base.check(
        set(p) == {"vocab", "tags", "symbols", "edges", "options", "weights"}, "unexpected contents"
    )
    result = RepairWriter(p, meta["factor_widths"], meta["training"]["semantic_count"])
    base.check(all(v.isfinite().all() for v in result.net.parameters()), "nonfinite writer")
    base.check(sum(v.numel() for v in result.net.parameters()) == meta["parameters"], "parameter drift")
    return result


def artifacts(tag, suite):
    if suite not in SUITES:
        raise ValueError("unexpected suite")
    return paired.artifacts(tag) if suite == "composition" else run.artifacts(tag, suite)


def setup(tag, suite):
    _, _, meta = provenance(tag)
    train, info = training(SEED, meta["manifest"]["copies"])
    base.check(info == meta["manifest"], "training rows changed")
    if suite == "composition":
        texts, items = paired.questions(train)
        identity = hashed(items)
    else:
        original, old, texts, items, identity = run.setup(suite)
        base.check(
            info["parent"] == old and train[: len(original)] == original, "original split changed"
        )
        base.check({s for _, s, _ in original} == {s for _, s, _ in train}, "additional program")
    base.check(set(texts).isdisjoint(q for q, _, _ in train), "raw question exposure")
    return texts, items, identity, train


def materials(tag, suite, texts, identity):
    model, report, meta = provenance(tag)
    files = FILES + tuple(run.CHALLENGE if suite == "challenge" else ())
    return dict(
        suite=suite,
        tag=tag,
        queries=hashed(texts),
        identity=identity,
        variants=list(VARIANTS),
        model=digest(model),
        training=digest(report),
        prompts=meta["manifest"]["training"],
        sources={f: digest(ROOT / f) for f in files},
    )


def predictions(tag, texts):
    net = writer(tag)
    return {k: base.generate(net, texts, mode=k) for k in VARIANTS}


def check(answers, texts):
    base.check(list(answers) == list(VARIANTS), "branch drift")
    for k, rows in answers.items():
        base.check(len(rows) == len(texts), "submission count drift")
        for q, row in zip(texts, rows, strict=True):
            base.check(
                set(row) == {"question_sha256", "answer", "diag"}
                and row["question_sha256"] == fingerprint(q)
                and row["diag"]["mode"] == "program_reason_" + k,
                "prediction drift",
            )


def verify(tag, suite, texts, identity, *, audit=False):
    file, receipt, _ = artifacts(tag, suite)
    stamp = digest(file)
    base.check(
        base.load(receipt) == dict(suite=suite, variants=list(VARIANTS), seal=stamp), "seal drift"
    )
    frozen = base.load(file)
    base.check(frozen["manifest"] == materials(tag, suite, texts, identity), "manifest drift")
    check(frozen["answers"], texts)
    if audit:
        base.check(frozen["answers"] == predictions(tag, texts), "replay mismatch")
    return stamp, frozen


def execute(tag, suite, stage):
    if stage not in ("seal", "judge", "audit"):
        raise ValueError("invalid stage")
    file, receipt, report = artifacts(tag, suite)
    texts, items, identity, train = setup(tag, suite)
    if stage == "seal":
        if any(f.exists() for f in (file, receipt, report)):
            raise FileExistsError("sealed")
        manifest = materials(tag, suite, texts, identity)
        answers = predictions(tag, texts)
        check(answers, texts)
        base.check(manifest == materials(tag, suite, texts, identity), "writer drift")
        stamp = base.once(file, dict(manifest=manifest, answers=answers))
        base.once(receipt, dict(suite=suite, variants=list(VARIANTS), seal=stamp))
        print("sealed", suite, stamp, len(texts), flush=True)
        return
    audit = stage == "audit"
    if not audit and report.exists():
        raise FileExistsError("use audit")
    stamp, frozen = verify(tag, suite, texts, identity, audit=audit)
    if suite == "composition":
        problems = paired.problems(texts, items)
        views, logs, vectors = run.isolated_rows(
            tag, suite, stamp, frozen["answers"], problems, base.TrainingScreen(train), audit
        )
        summary = dict(
            models={k: paired.metrics(v) for k, v in views.items()},
            difference=run.paired_effects(views, [p[3]["group"] for p in problems], paired.passed),
            judgments=logs,
            vectors=vectors,
        )
    else:
        summary = run.assess(tag, suite, stamp, frozen, texts, items, train, audit)
    summary.update(
        protocol="One sealed answer per branch. No pooling or execution feedback. Challenge requires new shapes; the other regressions report functional passes on finite inputs. The paired wording test reuses the original evaluation split.",
        attempts=1,
        pyodide="0.27.7",
        complexity_checked=False,
        seal=stamp,
        manifest=frozen["manifest"],
    )
    base.check(verify(tag, suite, texts, identity)[0] == stamp, "seal changed during scoring")
    if audit:
        base.check(base.load(report) == summary, "summary drift")
    else:
        base.once(report, summary)
    print(stage, report.name, digest(report), flush=True)
    if suite == "composition":
        for k, v in summary["models"].items():
            print(k, v["paired"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--suite", choices=SUITES)
    p.add_argument("--stage", choices=("seal", "judge", "audit"))
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for stage in [a.stage] if a.stage else ("seal", "judge", "audit"):
        for suite in [a.suite] if a.suite else SUITES:
            seal, receipt, report = artifacts(a.tag, suite)
            if not a.stage and (
                (stage == "seal" and seal.exists() and receipt.exists())
                or (stage == "judge" and report.exists())
            ):
                continue
            print(stage, suite, flush=True)
            execute(a.tag, suite, stage)
