"""Seal and replay a single intervention candidate on all declared regressions."""

from __future__ import annotations

import argparse

import torch

from . import program_actions_run as evaluation
from . import program_align_cues_probe as probe
from . import program_align_run as protocol
from . import program_binder_run as base
from . import program_reason_composition as paired
from .continual import digest
from .induction_audit import family
from .program_actions_run import hashed
from .program_align_challenge import reviewed
from .program_align_cues import Cues, attach
from .program_align_cues_course import teaching_pairs
from .program_align_cues_fit import ARCHITECTURE, sources
from .program_align_fit import PARENT, ROOT, manifest, path
from .program_align_lowmem import checkpoint
from .program_binder import sentence
from .program_contract_run import CHALLENGE
from .program_provenance import fingerprint
from .program_repair_run import FILES, setup, writer

SUITES = ("challenge", "composition", "development", "linked")
BRANCHES = ("parent", "cues")
STAGES = ("seal", "judge", "audit")


def artifacts(tag, suite):
    if suite not in SUITES:
        raise ValueError("unknown suite")
    return (
        path(tag, f"_{suite}_seal.json"),
        path(tag, f"_{suite}_receipt.json"),
        path(tag, f"_{suite}.json", report=True),
    )


def ancestor(tag):
    saved = base.load(path(tag, "_training.json", report=True))
    base.check(
        saved["tag"] == tag
        and saved["architecture"] == ARCHITECTURE
        and saved["sha256"] == digest(path(tag, ".pt"))
        and saved["origin"] == manifest()[0]
        and saved["sources"] == sources(),
        "training state drift",
    )
    return saved


def networks(tag):
    meta = ancestor(tag)
    record = torch.load(path(tag, ".pt"), weights_only=True, map_location="cpu")
    base.check(
        set(record) == {"head", "extra", "report"}
        and {**record["report"], "sha256": meta["sha256"]} == meta,
        "invalid package",
    )
    reference = writer(PARENT)
    extra = record["extra"]
    head = Cues(len(reference.vocab) + 2 + len(extra), len(reference.symbols))
    head.load_state_dict(record["head"])
    base.check(
        sum(p.numel() for p in head.parameters()) == meta["trainable"]
        and all(torch.isfinite(p).all() for p in head.parameters())
        and extra == sorted(set(extra)),
        "invalid cue head",
    )
    candidate = attach(reference, head.eval(), extra)
    candidate.net.eval()
    return reference, candidate


def extend(train, meta):
    examples, codes, info = teaching_pairs(meta["seed"], meta["epochs"])
    spec = meta["training"]["minimal_pairs"]
    base.check(all(v == spec[k] for k, v in info.items()), "additional course drift")
    allowed = {s for _, s, _ in train}
    base.check(allowed.issuperset(codes.values()), "new target derivation")
    additions = [
        (q, codes[task], "cue_views")
        for a, b, first, second, _ in examples
        for task, q in ((a, first), (b, second))
    ]
    return [*train, *additions], hashed(additions)


def queries(tag, suite):
    meta = ancestor(tag)
    old = suite if suite != "linked" else "composition"
    texts, items, identity, train = setup(PARENT, old)
    history, extension = extend(train, meta)
    if suite == "linked":
        texts, items = probe.questions(history)
        identity = hashed(items)
    added = history[len(train) :]
    # Retain the original regression denominators even where the old writer
    # has exposure. None of the new views may match an evaluation prompt.
    base.check(
        set(map(sentence, texts)).isdisjoint(sentence(q) for q, _, _ in added),
        "new question exposure",
    )
    if suite == "challenge":
        base.check(
            len(texts) == 20 and identity == hashed(texts), "challenge size drift"
        )
    return texts, items, identity, history, extension


def materials(tag, suite, texts, identity, extension):
    meta = ancestor(tag)
    files = (
        *FILES,
        *CHALLENGE,
        "program_align_run.py",
        "program_align_challenge.py",
        "program_align_cues_probe.py",
        "program_align_cues_run.py",
    )
    return {
        "tag": tag,
        "suite": suite,
        "branches": list(BRANCHES),
        "queries": hashed(texts),
        "identity": identity,
        "additional_views": extension,
        "course": meta["origin"]["course"],
        "parent": meta["origin"]["model"],
        "model": meta["sha256"],
        "report": digest(path(tag, "_training.json", report=True)),
        "sources": {f: digest(ROOT / f) for f in files},
    }


def generate(tag, texts):
    models = networks(tag)
    answers = {key: [] for key in BRANCHES}
    for start in range(0, len(texts), 32):
        checkpoint()
        batch = texts[start : start + 32]
        for name, model in zip(BRANCHES, models, strict=True):
            outcomes = model.generate(batch, mode="revision")
            for query, row in zip(batch, outcomes, strict=True):
                row["diag"]["conditioning"] = name
                answers[name].append({"question_sha256": fingerprint(query), **row})
        print("generated", min(start + 32, len(texts)), "/", len(texts), flush=True)
    return answers


def validate(texts, answers):
    base.check(list(answers) == list(BRANCHES), "invalid branch order")
    for key, rows in answers.items():
        for text, row in zip(texts, rows, strict=True):
            base.check(
                set(row) == {"question_sha256", "answer", "diag"}
                and row["question_sha256"] == fingerprint(text)
                and row["diag"]["mode"] == "program_reason_revision"
                and row["diag"]["conditioning"] == key,
                "submission drift",
            )


def verify(tag, suite, texts, identity, extension, *, audit=False):
    seal, receipt, _ = artifacts(tag, suite)
    stamp = digest(seal)
    base.check(
        base.load(receipt)
        == {"seal": stamp, "suite": suite, "branches": list(BRANCHES)},
        "invalid receipt",
    )
    frozen = base.load(seal)
    base.check(
        frozen["manifest"] == materials(tag, suite, texts, identity, extension),
        "material drift",
    )
    validate(texts, frozen["answers"])
    if audit:
        base.check(generate(tag, texts) == frozen["answers"], "regeneration drift")
    return stamp, frozen


def compare(rows, labels):
    results = protocol.compare(
        {"parent": rows["parent"], "aligned": rows["cues"]}, labels
    )
    for group in results.values():
        group["statuses"]["cues"] = group["statuses"].pop("aligned")
    return results


def grade(suite, items, texts, history, tag, stamp, answers, audit):
    screen = base.TrainingScreen(history)
    if suite == "challenge":
        taught = {s for _, s, _ in history}
        controls = {family(s) for s in taught | screen.normalized}
        base.check(None not in controls, "unsupported training source")
        problems = evaluation.suite("challenge", items, taught)
        labels = ["challenge"] * len(problems)
    elif suite in ("composition", "linked"):
        problems = paired.problems(texts, items)
        labels = [p[3]["group"] for p in problems]
        if suite == "linked":
            labels = [probe.NAMES[i // paired.PAIRS] for i in range(len(texts))]
    else:
        problems = base.tests_after_seal(items)
        labels = [item.group for item in items]
    old_guard = protocol.guard
    protocol.guard = checkpoint
    try:
        views, logs, vectors = protocol.isolated(
            tag, suite, stamp, answers, problems, screen, audit
        )
    finally:
        protocol.guard = old_guard
    scores = {}
    for name, rows in views.items():
        if suite == "challenge":
            scores[name] = reviewed(rows, answers[name], problems, screen, controls)
        elif suite == "composition":
            scores[name] = paired.metrics(rows)
        elif suite == "linked":
            scores[name] = probe.metrics(rows)
        else:
            scores[name] = base.measure(items, rows, screen)
    return scores, compare(views, labels), logs, vectors


def execute(tag, suite, stage):
    seal, receipt, report = artifacts(tag, suite)
    base.check(stage in STAGES, "unknown stage")
    texts, items, identity, history, extension = queries(tag, suite)
    if stage == "seal":
        if any(f.exists() for f in (seal, receipt, report)):
            raise FileExistsError("already sealed")
        before = materials(tag, suite, texts, identity, extension)
        answers = generate(tag, texts)
        validate(texts, answers)
        base.check(
            before == materials(tag, suite, texts, identity, extension),
            "generation drift",
        )
        stamp = base.once(seal, {"manifest": before, "answers": answers})
        base.once(receipt, {"seal": stamp, "suite": suite, "branches": list(BRANCHES)})
        print("sealed", suite, stamp, flush=True)
        return
    audit = stage == "audit"
    if report.exists() and not audit:
        raise FileExistsError("use audit")
    stamp, frozen = verify(tag, suite, texts, identity, extension, audit=audit)
    scores, changes, logs, vectors = grade(
        suite, items, texts, history, tag, stamp, frozen["answers"], audit
    )
    result = {
        "protocol": "Frozen repair writer versus causal span attention. Each branch commits one answer per question before the judge. The same training overlap screen includes every new utterance for both arms. Linked and corrected wording reuse the reserved composition split and test vectors. No selection, retries or execution feedback.",
        "models": scores,
        "changes": changes,
        "judgments": logs,
        "vectors": vectors,
        "manifest": frozen["manifest"],
        "seal": stamp,
        "attempts": 1,
        "pyodide": "0.27.7",
        "complexity_checked": False,
    }
    base.check(
        verify(tag, suite, texts, identity, extension)[0] == stamp, "seal changed"
    )
    if audit:
        base.check(base.load(report) == result, "summary drift")
    else:
        base.once(report, result)
    print(stage, suite, changes["all"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--suite", choices=SUITES)
    parser.add_argument("--stage", choices=STAGES)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print("initial MiB", checkpoint(starting=True), flush=True)
    for phase in [args.stage] if args.stage else STAGES:
        for group in [args.suite] if args.suite else SUITES:
            sealed, receipt, result = artifacts(args.tag, group)
            if args.stage is None and (
                (phase == "seal" and sealed.exists() and receipt.exists())
                or (phase == "judge" and result.exists())
            ):
                continue
            print(phase, group, "free MiB", checkpoint(), flush=True)
            execute(args.tag, group, phase)
