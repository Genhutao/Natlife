"""Reconcile all N1 induction experiments without executing any program.

Rebuild after training the original n1_duplex and construct models. These
commands run on two CPU threads unless a training entry point sets one.
    python -B -m natlife.induction_train
    python -B -m natlife.induction_interface
    python -B -m natlife.induction_rank
    python -B -m natlife.induction_eval
    python -B -m natlife.induction_audit
    python -B -m natlife.induction_probe
    python -B -m natlife.induction_sections
    python -B -m natlife.induction_section_eval
    python -B -m natlife.induction_transfer
    python -B -m natlife.induction_mixture
    python -B -m natlife.induction_dual_eval
    python -B -m natlife.induction_counterfactual
    python -B -m natlife.induction_evidence --recheck

The evaluation commands need the original offline Pyodide judge. The
default evidence command needs just the committed archives, no weights.
The --recheck option also verifies local weights and historical manifests.
"""

import argparse
import json
from collections import Counter

import torch

from .concept_train import ROOT
from .continual import digest
from .induction_eval import commit
from .program_provenance import fingerprint


def require(valid, msg):
    if not valid:
        raise ValueError(msg)


def facts(rows, count, total):
    # Never decrease the denominator after removing historical matches.
    require(len(rows) == count and sum(r["total"] for r in rows) == total, "suite changed")
    for r in rows:
        require(0 <= r["passed"] <= r["total"], "invalid case count")
        require(
            (r["passed"] == r["total"]) == (r["status"] == "small_cases_passed"), "unverified success"
        )
        require(r["submission"] == fingerprint(r["answer"]), "unknown submission")
        origin = r["origin"]
        if origin["exact"] or origin["structure"] or origin["same_question"]:
            require(origin["overlap"], "provenance disagreement")

    def whole(row):
        return row["status"] == "small_cases_passed"

    independent = [r for r in rows if not r["origin"]["overlap"]]
    return dict(
        questions=count,
        samples=total,
        status=Counter(r["status"] for r in rows),
        passed=sum(whole(r) for r in rows),
        samples_passed=sum(r["passed"] for r in rows),
        exact_training_program=sum(int(r["origin"]["exact"]) for r in rows),
        structural_training_match=sum(int(r["origin"]["structure"]) for r in rows),
        exact_training_program_passes=sum(int(whole(r) and r["origin"]["exact"]) for r in rows),
        no_overlap_programs=len(independent),
        no_overlap_samples_passed=sum(r["passed"] for r in independent),
        independent_pass_upper_bound=sum(whole(r) for r in independent),
    )


def evidence():
    archive = {}

    def read(name):
        path = ROOT / "results" / (name + ".json")
        archive[name] = digest(path)
        return json.loads(path.read_text(encoding="utf8"))

    baseline = read("construct_blend")
    require(
        read("construct_audit")["verified"]["blend"]["result"] == archive["construct_blend"],
        "changed baseline",
    )
    sources = {"construct_blend": baseline}
    for study, stem, names in (
        ("base", "induction_", ("standalone", "combined")),
        ("sections", "induction_section_", ("sections",)),
        ("transfer", "induction_dual_", ("transfer", "mixture")),
    ):
        frozen = read(stem + "sealed")
        observed = read(stem + "evaluation")
        require(
            observed["source"] == archive[stem + "sealed"]
            and observed["baseline"] == archive["construct_blend"],
            "changed experiment",
        )
        for name in names:
            data = observed if study == "sections" else observed["branches"][name]
            sealed = frozen["submissions"] if study == "sections" else frozen["submissions"][name]
            require(
                data["source"] == archive[stem + "sealed"] and data["attempts"] == 1,
                "judge input differs",
            )
            require(data["pyodide"] == "0.27.7" and not data["complexity_checked"], "judge changed")
            for item, row, base in zip(sealed, data["cases"], baseline["cases"], strict=True):
                require(all(row[k] == v for k, v in item.items()), "prediction differs")
                require(
                    row["question_sha256"] == base["question_sha256"] and row["total"] == base["total"],
                    "question differs",
                )
            sources[name] = data
    studies = {}
    for name, data in sources.items():
        hard = facts(data["cases"][:20], 20, 1373)
        pairs = facts(data["cases"][20:], 48, 576)
        if name != "construct_blend":
            require(
                hard["independent_pass_upper_bound"] / 20 == data["upper_bound"],
                "incorrect independent denominator",
            )
        studies[name] = {"challenge": hard, "pairs": pairs}
    probe = read("induction_counterfactual")
    writer = read("induction_writer")
    student = read("induction_transfer")
    route = read("induction_mixture")
    require(
        (writer["sha256"], student["sha256"], route["sha256"])
        == (probe["teacher"], probe["transfer"], probe["router"]),
        "counterfactual mismatch",
    )
    require(
        writer["training"] == student["training"] == route["training"] == probe["manifest"],
        "training mismatch",
    )
    require(student["decoder_unchanged"] and student["teacher"] == writer["sha256"], "teacher mismatch")
    require(
        probe["excluded_from_calibration"]["programs"] == route["validation"], "wrong probe partition"
    )
    output = dict(
        protocol="Each branch is a frozen model. Whole-problem counts include training matches only in the raw column. Independent figures retain all denominators. Passing finite examples does not demonstrate complexity or unrestricted correctness.",
        caveat="Versions share the same evaluation suites. Never pool successes or treat later runs as fresh unseen suites. Exact counterfactual matches concern greedy positional code on historical demonstrations, not hard-task correctness.",
        source=digest(ROOT / "induction_evidence.py"),
        archives=archive,
        studies=studies,
        historical_probe={k: probe[k] for k in ("before_calibration", "excluded_from_calibration")},
    )
    commit(ROOT / "results/induction_evidence.json", output)
    for name, result in studies.items():
        h = result["challenge"]
        print(
            name,
            h["passed"],
            h["independent_pass_upper_bound"],
            h["samples_passed"],
            h["no_overlap_samples_passed"],
            result["pairs"]["passed"],
            flush=True,
        )


def check_local():
    from .induction_audit import inspect
    from .induction_dual_eval import evaluate as dual
    from .induction_section_eval import evaluate as sections

    inspect()
    sections(audit=True)
    dual(audit=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--recheck", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if args.recheck:
        check_local()
    evidence()
