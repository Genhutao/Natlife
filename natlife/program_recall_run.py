"""Sealed, one-shot evaluation of an existing recurrent program checkpoint.

The writer receives just the current questions and a frozen package of
network weights, vocabulary and lexical fragments. The original 150-question
protocol obtains the test vectors only after sealing all predictions.
"""

from __future__ import annotations

import argparse
from collections import Counter
from types import SimpleNamespace

import torch

from .continual import digest
from .induction_audit import family
from .order_concepts import canonical
from .order_fit import ROOT, STORE
from .order_reader import surface
from .order_varied_run import protocol
from .program_actions_run import ScopeScreen
from .program_provenance import structural
from .program_recall import Writer, generate
from .program_recall_fit import REPORT, SEED, WEIGHTS, course, data, evaluate


def assess(row, forms, validation):
    """A small-case pass is at most a candidate for independent completion."""
    outcome = row["status"] == "small_cases_passed"
    record = row["origin"]
    code = row["answer"]
    signature = family(code)
    same = signature is not None and signature in forms
    same_validation = signature is not None and signature in validation
    eligible = (
        outcome
        and row["static"]
        and row["diag"]["ended"]
        and signature is not None
        and not same
        and not same_validation
        and not record["overlap"]
    )
    return Counter(
        finished=int(row["diag"]["ended"]),
        parseable=int(bool(code) and structural(code) is not None),
        same_family=int(same),
        same_validation_family=int(same_validation),
        same_family_pass=int(same and outcome),
        prompt_overlap=int(record["surface_overlap"]),
        canonical_overlap=int(record["canonical_overlap"]),
        novel_family_candidate=int(eligible),
    )


class CourseScreen(ScopeScreen):
    """Cover both historical programs and all programs taught to this model."""

    def __init__(self, history, training, validation):
        union = [*history, *((q, s, "ordered_or_historical") for q, s in training)]
        super().__init__(union)
        exposed = {q for q, _ in training} | {q for q, _ in validation}
        self.surface = {surface(q) for q in exposed}
        self.canonical = {canonical(q) for q in exposed}

    def check(self, question, prompt, program):
        record = super().check(question, prompt, program)
        record["surface_overlap"] = any(surface(t) in self.surface for t in (question, prompt))
        record["canonical_overlap"] = any(canonical(t) in self.canonical for t in (question, prompt))
        record["overlap"] |= record["surface_overlap"] or record["canonical_overlap"]
        return record


def load_validated(prog):
    train, dev, info, history, ordered = course()
    package = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    report = package.pop("report")
    prog.check(set(package) == {"terms", "units", "weights"}, "unexpected inference data")
    stamp = digest(WEIGHTS)
    prog.check(dict(report, sha256=stamp) == prog.load(REPORT), "training record drift")
    prog.check(report["meta"] == info and report["seed"] == SEED, "training source drift")
    terms, units, rows = data(train)
    prog.check(terms == package["terms"] and units == package["units"], "vocabulary drift")
    prog.check(len(rows) == info["programs"], "program count changed")
    net = Writer(package).net
    n = sum(p.numel() for p in net.parameters())
    prog.check(
        n == report["parameters"]
        and len(terms) == report["words"]
        and len(units) == report["pieces"] + 3,
        "model size drift",
    )
    prog.check(all(t.isfinite().all() for t in package["weights"].values()), "non-finite parameter")
    sample = set(list(dict.fromkeys(s for _, s in train))[::24])
    seen = [(q, s) for q, s in train if s in sample][:160]
    prog.check(
        evaluate(package, seen) == report["known"] and evaluate(package, dev) == report["held"],
        "training diagnostics changed",
    )
    print("verified", stamp, n, report["held"], flush=True)
    return package, train, dev, history, ordered, stamp, report


def experiment():
    prog = protocol()
    prog.MODEL = WEIGHTS
    prog.SEAL = STORE / "program_recall_seal.json"
    prog.RECEIPT = STORE / "program_recall_receipt.json"
    prog.DETAIL = STORE / "program_recall_verdicts.json"
    prog.REPORT = ROOT / "results/program_recall_program.json"
    # The shared runner hashes two assets on sealing and between groups.
    # There is no fallback model. Use this slot to pin the training report.
    suite_files = prog.prior.FILES
    prog.prior = SimpleNamespace(MODEL=REPORT, tasks=prog.prior.tasks, suite=prog.prior.suite)
    package, train, dev, history, ordered, stamp, report = load_validated(prog)
    prog.programs = SimpleNamespace(ScopeScreen=lambda full: CourseScreen(full, train, dev))
    prog.generate = generate
    original = prog.score
    held_families = {family(s) for _, s in dev}
    taught = {family(s) for s in {src for _, src in train}}
    prog.check(
        None not in taught | held_families and taught.isdisjoint(held_families), "invalid family split"
    )

    def score(key, rows, answers, suite, screen, implied, forms):
        stats = original(key, rows, answers, suite, screen, implied, forms)
        prog.check(taught <= forms, "unaccounted training family")
        counts = Counter()
        for row in rows:
            prog.check(row["diag"]["mode"] == "program_recall", "unexpected decoder")
            counts.update(assess(row, forms, held_families))
        # No external formal representation, so no plan labels to grade.
        if key == prog.FRESH:
            stats["semantics"] = {
                k: v for k, v in stats["semantics"].items() if k not in ("correct", "paired_plans")
            }
        stats["attribution"]["recurrent_pass"] = stats["attribution"].pop("prior_decoder_pass")
        stats["recall"] = dict(counts)
        return stats

    prog.score = score
    files = (
        *prog.SOURCES,
        *suite_files,
        "order_varied_run.py",
        "order_concepts.py",
        "program_recall_run.py",
    )
    meta = dict(
        model=stamp,
        prior=digest(REPORT),
        prior_role="Hash of training report only. No backup writer.",
        inference="Single recurrent piece decoder, no reference code, no test execution, no repair, no compiler.",
        independence="Original screen plus active training programs, normalized question overlap, AST families after identifier and literal erasure, validation family, static and completion checks. Candidate count is an upper bound before complexity review.",
        training=report["meta"],
        seed=prog.SEED,
        sources={f: digest(ROOT / f) for f in files},
    )
    return prog, history, ordered, meta, package


def run(step):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    prog, history, ordered, meta, package = experiment()
    groups = prog.tasks()
    if step in ("all", "seal"):
        prog.seal(groups, meta, package, None)
    if step in ("all", "judge", "audit"):
        if step != "audit" and prog.REPORT.exists():
            raise FileExistsError("already judged")
        prog.judge(groups, history, ordered, meta, package, None, step == "audit")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("all", "seal", "judge", "audit"))
    run(**vars(parser.parse_args()))
