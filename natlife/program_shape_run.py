"""Fixed public development split only. Never evaluate executable candidates on this host.

python -m natlife.program_shape_run seal a
python -m natlife.program_shape_run judge a
python -m natlife.program_shape_run audit a
"""

from __future__ import annotations

import argparse
from collections import Counter

import torch

from . import program_binder_run as base
from .continual import digest
from .program_actions_run import hashed
from .program_binder_fit import RESULTS, ROOT, metadata, teaching
from .program_provenance import fingerprint
from .program_shape import ShapeWriter
from .program_shape_fit import path, sources
from .program_shape_labels import FIELDS

VARIANTS = ("shape", "shape_disabled")


def provenance(tag):
    report = path(tag, "_training.json", RESULTS)
    model = path(tag, ".pt")
    saved = base.load(report)
    base.check(
        saved["architecture"] == "shape" and saved["tag"] == tag, "wrong shape run"
    )
    base.check(saved["sha256"] == digest(model), "weight drift")
    base.check(saved["manifest"]["sources"] == metadata(), "parent sources changed")
    base.check(
        saved["shape"]["field_digest"] == hashed(FIELDS), "shape vocabulary drift"
    )
    base.check(saved["extra_sources"] == sources(), "additional source drift")
    return model, report, saved


def writer(tag, *, use_shapes=True):
    model, _, saved = provenance(tag)
    package = torch.load(model, map_location="cpu", weights_only=True)
    report = package.pop("report")
    base.check(dict(**report, sha256=digest(model)) == saved, "model report drift")
    base.check(
        set(package) == {"vocab", "tags", "symbols", "edges", "options", "weights"},
        "unexpected inference data",
    )
    result = ShapeWriter(package, report["factor_widths"], use_shapes=use_shapes)
    base.check(
        sum(p.numel() for p in result.net.parameters()) == report["parameters"],
        "parameter drift",
    )
    base.check(
        all(p.isfinite().all() for p in result.net.parameters()), "invalid weights"
    )
    return result


def manifest(tag, cases, info):
    model, report, saved = provenance(tag)
    base.check(saved["manifest"] == info, "teaching split drift")
    return {
        "tag": tag,
        "weights": digest(model),
        "training_report": digest(report),
        "training": info,
        "variants": list(VARIANTS),
        "development": hashed([c.identity() for c in cases]),
        "rewrite_seed": base.SEED,
        "source": {
            name: digest(ROOT / name) for name in (*base.FILES, "program_shape_run.py")
        },
    }


def predict(tag, variant, questions):
    base.check(variant in VARIANTS, "unexpected branch")
    return base.generate(writer(tag, use_shapes=variant == "shape"), questions)


def seal(tag, cases, info):
    archive, receipt = path(tag, "_seal.json"), path(tag, "_receipt.json")
    if archive.exists() or receipt.exists():
        raise FileExistsError("already sealed")
    stamp = manifest(tag, cases, info)
    queries = [c.question for c in cases]
    # No test inputs, references or prior answers in either call.
    answers = {variant: predict(tag, variant, queries) for variant in VARIANTS}
    base.check(stamp == manifest(tag, cases, info), "metadata drift during generation")
    frozen = base.once(archive, {"manifest": stamp, "answers": answers})
    base.once(
        receipt,
        {
            "seal": frozen,
            "development": stamp["development"],
            "variants": list(VARIANTS),
        },
    )
    print("sealed", frozen, flush=True)


def verify(tag, cases, info, *, regenerate=False):
    archive = path(tag, "_seal.json")
    receipt = base.load(path(tag, "_receipt.json"))
    frozen = base.load(archive)
    stamp = digest(archive)
    base.check(
        receipt
        == {
            "seal": stamp,
            "development": frozen["manifest"]["development"],
            "variants": list(VARIANTS),
        },
        "seal receipt drift",
    )
    base.check(
        frozen["manifest"] == manifest(tag, cases, info), "development manifest drift"
    )
    base.check(list(frozen["answers"]) == list(VARIANTS), "unexpected branch")
    queries = [c.question for c in cases]
    expected = [fingerprint(q) for q in queries]
    for variant, rows in frozen["answers"].items():
        base.check(
            [item["question_sha256"] for item in rows] == expected,
            "question stream drift",
        )
        base.check(
            all(
                set(x) == {"question_sha256", "answer", "diag"}
                and x["diag"]["mode"] == "program_" + variant
                for x in rows
            ),
            "unexpected output",
        )
        if regenerate:
            base.check(predict(tag, variant, queries) == rows, "regeneration drift")
    return stamp, frozen


def shape_effect(cases, answers, details):
    """Observe changes between the two sealed decisions. No selection or pooling."""
    groups = {}
    enabled, disabled = (answers[k] for k in VARIANTS)
    for i, (case, on, off) in enumerate(zip(cases, enabled, disabled, strict=True)):
        counts = groups.setdefault(
            case.group, {"total": 0, "changed": 0, "gained": 0, "lost": 0}
        )
        counts["total"] += 1
        counts["changed"] += int(on["answer"] != off["answer"])
        a, b = (
            details[i, item["answer"]]["status"] == "small_cases_passed"
            for item in (on, off)
        )
        counts["gained"] += int(a and not b)
        counts["lost"] += int(b and not a)
    return groups


def judge(tag, train, cases, info, *, audit=False):
    report = path(tag, ".json", RESULTS)
    if report.exists() and not audit:
        raise FileExistsError("use audit to check an existing report")
    stamp, frozen = verify(tag, cases, info, regenerate=audit)
    screen = base.TrainingScreen(train)
    # Existing runner constructs tests only after sealing. Its isolated judge and
    # scope-normalized overlap screen are shared, including all scoring rules.
    details, logs, vectors = base.judge_rows(
        "shape_" + tag, frozen, cases, screen, stamp, audit
    )
    summary = {
        "protocol": "Fixed development only. One greedy AST per question per branch. "
        "Same weights with and without shape conditioning. No pooling. "
        "Finite tests do not establish algorithmic novelty.",
        "seal": stamp,
        "manifest": frozen["manifest"],
        "vectors": vectors,
        "judgments": logs,
        "pyodide": "0.27.7",
        "attempts": 1,
        "complexity_checked": False,
        "distinct_judgments": len(details),
        "models": {},
    }
    for variant, outputs in frozen["answers"].items():
        rows = [
            dict(details[i, item["answer"]], diag=item["diag"])
            for i, item in enumerate(outputs)
        ]
        summary["models"][variant] = base.measure(cases, rows, screen)
        print("model", variant, summary["models"][variant], flush=True)
    summary["shape_effect"] = shape_effect(cases, frozen["answers"], details)
    print("shape effect", summary["shape_effect"], flush=True)
    base.check(verify(tag, cases, info)[0] == stamp, "seal changed during judgment")
    if audit:
        base.check(base.load(report) == summary, "report drift")
        print("audited", digest(report), flush=True)
    else:
        print("report", base.once(report, summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("seal", "judge", "audit"))
    parser.add_argument("tag")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    train, info, partitions = teaching()
    cases = base.partition(train, partitions)
    print("development", Counter(c.group for c in cases), flush=True)
    if args.step == "seal":
        seal(args.tag, cases, info)
    else:
        judge(args.tag, train, cases, info, audit=args.step == "audit")
