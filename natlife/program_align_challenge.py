"""Frozen post-training challenge for the pointer and language studies.

No challenge test vectors are constructed before all three submission lists
are committed. Only the isolated pre-existing browser judge executes programs.
The published fixed set has previously been used for diagnostics.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from . import program_actions_run as evaluation
from . import program_align_language_run as language
from . import program_align_run as pointer
from . import program_binder_run as base
from .continual import digest
from .induction_audit import family
from .program_actions_run import hashed
from .program_align_fit import PARENT, ROOT, manifest, path
from .program_align_lowmem import checkpoint
from .program_contract_run import CHALLENGE
from .program_provenance import fingerprint
from .program_repair_run import FILES, setup

BRANCHES = ("parent", "aligned", "language")
MODES = ("program_reason_revision", "program_align", "program_reason_revision")


def files(tag):
    return (
        path(tag, "_challenge_seal.json"),
        path(tag, "_challenge_receipt.json"),
        path(tag, "_challenge.json", report=True),
    )


def sources():
    return {
        p: digest(ROOT / p)
        for p in (
            *FILES,
            *CHALLENGE,
            "program_align_run.py",
            "program_align_language_run.py",
            "program_align_lowmem.py",
            Path(__file__).name,
        )
    }


def materials(tag, tree, lang, texts):
    ancestry = manifest()[0]
    models = {}
    for name in (tree, lang):
        report = path(name, "_training.json", report=True)
        record = base.load(report)
        weight = digest(path(name, ".pt"))
        base.check(
            record["tag"] == name
            and record["origin"] == ancestry
            and record["sha256"] == weight,
            "changed training state",
        )
        models[name] = {"report": digest(report), "weight": weight}
    base.check(tree != lang, "distinct candidates required")
    return {
        "tag": tag,
        "suite": "challenge",
        "tree": tree,
        "lang": lang,
        "models": models,
        "parent": ancestry["model"],
        "course": ancestry["course"],
        "branches": list(BRANCHES),
        "queries": hashed(texts),
        "sources": sources(),
    }


def generate(tree, lang, texts):
    aligned = pointer.load_writer(tree)
    reference, contextual = language.networks(lang)
    results = {}
    for key, model, mode in (
        ("parent", reference, "revision"),
        ("aligned", aligned, "aligned"),
        ("language", contextual, "revision"),
    ):
        checkpoint()
        rows = model.generate(texts, mode=mode)
        results[key] = [
            {"question_sha256": fingerprint(q), **r}
            for q, r in zip(texts, rows, strict=True)
        ]
    return results


def submissions(rows, texts):
    base.check(len(texts) == len(set(texts)) == 20, "challenge size changed")
    base.check(list(rows) == list(BRANCHES), "unrecognized model list")
    for key, mode in zip(BRANCHES, MODES, strict=True):
        for row, question in zip(rows[key], texts, strict=True):
            base.check(
                set(row) == {"question_sha256", "answer", "diag"}
                and row["question_sha256"] == fingerprint(question)
                and row["diag"]["mode"] == mode,
                "wrong query, method, or submission format",
            )


def verify(tag, tree, lang, texts, *, audit=False):
    seal, receipt, _ = files(tag)
    stamp = digest(seal)
    base.check(
        base.load(receipt) == {"seal": stamp, "branches": list(BRANCHES)},
        "seal receipt drift",
    )
    frozen = base.load(seal)
    base.check(
        frozen["manifest"] == materials(tag, tree, lang, texts),
        "model or challenge drift",
    )
    submissions(frozen["answers"], texts)
    if audit:
        base.check(generate(tree, lang, texts) == frozen["answers"], "replay mismatch")
    return stamp, frozen


def reviewed(rows, submissions, problems, screen, controls):
    metric = evaluation.reviewed(
        "challenge", submissions, problems, rows, screen, controls
    )
    flags = []
    for i, row in enumerate(rows):
        complete = row["status"] == "small_cases_passed"
        code = row["answer"]
        overlap = row["origin"]["overlap"] or family(code) in controls
        eligible = bool(
            complete
            and row["static"]
            and row["diag"]["ended"]
            and not overlap
            and base.forms(code)
        )
        flags.append(
            {
                "index": i,
                "status": row["status"],
                "passed": row["passed"],
                "total": row["total"],
                "same_prompt": bool(row["origin"]["same_question"]),
                "overlap": bool(overlap),
                "independent_candidate": eligible,
            }
        )
    metric["independent_candidates"] = sum(x["independent_candidate"] for x in flags)
    base.check(
        metric["independent_candidates"] <= metric["independent_new_shape"],
        "weaker independence filter",
    )
    metric["items"] = flags
    return metric


def run(tag, tree, lang, stage):
    seal, receipt, report = files(tag)
    texts, items, identity, train = setup(PARENT, "challenge")
    base.check(
        len(texts) == 20 and hashed(texts) == identity, "challenge grouping drift"
    )
    if stage == "seal":
        if any(p.exists() for p in (seal, receipt, report)):
            raise FileExistsError("already sealed")
        initial = materials(tag, tree, lang, texts)
        answers = generate(tree, lang, texts)
        submissions(answers, texts)
        base.check(initial == materials(tag, tree, lang, texts), "changed during seal")
        stamp = base.once(seal, {"manifest": initial, "answers": answers})
        base.once(receipt, {"seal": stamp, "branches": list(BRANCHES)})
        print("sealed", stamp, flush=True)
        return
    audit = stage == "audit"
    if not audit and report.exists():
        raise FileExistsError("use audit")
    stamp, data = verify(tag, tree, lang, texts, audit=audit)
    # No generator receives the task objects, training programs or test vectors.
    taught = {code for _, code, _ in train}
    screen = base.TrainingScreen(train)
    controls = {family(code) for code in taught | screen.normalized}
    base.check(None not in controls, "malformed training program")
    problems = evaluation.suite("challenge", items, taught)
    old_guard = pointer.guard
    pointer.guard = checkpoint
    try:
        views, logs, vectors = pointer.isolated(
            tag, "challenge", stamp, data["answers"], problems, screen, audit
        )
    finally:
        pointer.guard = old_guard
    scores = {
        name: reviewed(rows, data["answers"][name], problems, screen, controls)
        for name, rows in views.items()
    }
    result = {
        "protocol": "Prior fixed 20-task regression. Independent single submissions. "
        "No code execution or branch choice by a model. Each matching answer to "
        "one question is judged once. Exclude normalized questions and code, "
        "scope-equivalent and literal-erased families. Finite examples do not "
        "establish algorithmic complexity or independent authorship.",
        "attempts": 1,
        "pyodide": "0.27.7",
        "complexity_checked": False,
        "models": scores,
        "judgments": logs,
        "vectors": vectors,
        "manifest": data["manifest"],
        "seal": stamp,
    }
    base.check(verify(tag, tree, lang, texts)[0] == stamp, "changed while judging")
    if audit:
        base.check(base.load(report) == result, "summary changed")
    else:
        base.once(report, result)
    for name, m in scores.items():
        print(stage, name, m["passed"], m["independent_candidates"], m["status"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--tree", default="tree1")
    p.add_argument("--lang", default="lang1")
    p.add_argument("--stage", choices=("seal", "judge", "audit"))
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print("initial free MiB", checkpoint(starting=True), flush=True)
    for stage in [args.stage] if args.stage else ("seal", "judge", "audit"):
        frozen, receipt, result = files(args.tag)
        if args.stage is None and (
            (stage == "seal" and frozen.exists() and receipt.exists())
            or (stage == "judge" and result.exists())
        ):
            continue
        run(args.tag, args.tree, args.lang, stage)
