"""Freeze one proposal per prompt before the external WASM grader is imported.

Run via python -B -m natlife.induction_section_eval after induction_sections.
Use --audit to validate a saved report without rerunning submitted code.
"""

import argparse
import json
import time

import torch

from .concept_train import ROOT
from .continual import digest
from .induction_eval import SOURCES, cases, commit, public_statements, summarize
from .program_provenance import fingerprint

FILES = (
    *SOURCES,
    "induction_sections.py",
    "induction_section_eval.py",
    "induction_audit.py",
    "program_model.py",
    "construct_model.py",
    "duplex_review.py",
    "timeline.py",
)
SEALED = ROOT / "results/induction_section_sealed.json"
REPORT = ROOT / "results/induction_section_evaluation.json"


def manifest(model, stats, parent):
    return dict(
        sources={n: digest(ROOT / n) for n in FILES},
        section=stats["sha256"],
        training=stats["training"],
        writer=stats["writer"],
        interface=stats["pointer"],
        previous=parent["sha256"],
        prior_stream=parent["stream"],
        challenge_seed=1729,
        pair_seed=4312,
        beam=model.width,
        threads=2,
    )


def seal():
    from .induction_sections import load

    model, stats, parent = load()
    archive = manifest(model, stats, parent)
    statements = public_statements()
    rows = []
    start = time.monotonic()
    for j in range(0, len(statements), 4):
        group = statements[j : j + 4]
        for q, (_, selected) in zip(group, model.generate(group), strict=True):
            answer, eos, diag = selected
            rows.append(dict(question_sha256=fingerprint(q), answer=answer, eos=eos, diag=diag))
        print("generated", len(rows), round(time.monotonic() - start, 1), flush=True)
    if manifest(model, stats, parent) != archive:
        raise ValueError("unexpected change during generation")
    archive.update(submissions=rows, generation_seconds=round(time.monotonic() - start, 2))
    return commit(SEALED, archive)


def verified():
    from .induction_audit import require
    from .induction_sections import load
    from .induction_train import corpus

    before = digest(SEALED)
    raw = json.loads(SEALED.read_text(encoding="utf8"))
    expected = manifest(*load())
    require(all(raw[k] == v for k, v in expected.items()), "model, source or seed changed")
    train, held = corpus()
    require(
        fingerprint(json.dumps([(p.source, p.statements) for p in train], ensure_ascii=False))
        == raw["training"],
        "changed training stream",
    )
    origins = {p.source for p in train + held}
    suite = cases(origins)
    submissions = raw["submissions"]
    require(len(suite) == len(submissions) == 68, "missing prompts")
    require(
        all(r["question_sha256"] == fingerprint(q[1]) for r, q in zip(submissions, suite, strict=True)),
        "changed prompts",
    )
    base = ROOT / "results/construct_blend.json"
    prior = json.loads(base.read_text(encoding="utf8"))
    audit = json.loads((ROOT / "results/construct_audit.json").read_text(encoding="utf8"))
    require(digest(base) == audit["verified"]["blend"]["result"], "baseline changed")
    return before, submissions, suite, origins, prior, digest(base)


def evaluate(audit=False):
    from .construct_eval import judge
    from .induction_audit import examine_cases, family, require
    from .program_provenance import Provenance, known

    start = time.monotonic()
    before, submissions, suite, training, prior, basis = verified()
    origins = Provenance(known("n1_duplex"))
    controls = {family(s) for s in training}
    require(None not in controls, "invalid historical source")
    if audit:
        data = json.loads(REPORT.read_text(encoding="utf8"))
        require(data["baseline"] == basis, "reference changed")
    else:
        data = dict(
            baseline=basis,
            summary={},
            checks={},
            protocol="One frozen program per statement. Small functional tests are an upper bound only. No complexity claim.",
        )
        judge(submissions, data, suite, before)
    require(data["attempts"] == 1 and not data["complexity_checked"], "incorrect judge format")
    require(data["source"] == before and data["pyodide"] == "0.27.7", "nonstandard judge")
    for tag, part, total in (("challenge", slice(0, 20), 1373), ("pairs", slice(20, None), 576)):
        rows = data["cases"][part]
        summary = summarize(rows, prior["cases"][part])
        checks = examine_cases(rows, submissions[part], suite[part], origins, controls)
        require(
            summary["samples"] == total
            and checks.get("passed_without_origin_match", 0) == summary["unmatched_passes"],
            "incorrect sample or origin counts",
        )
        print(tag, summary, checks, flush=True)
        if audit:
            require(
                data["summary"][tag] == summary and data["checks"][tag] == checks, "changed aggregates"
            )
        else:
            data["summary"][tag] = summary
            data["checks"][tag] = checks
    require(before == digest(SEALED), "submissions changed")
    upper = data["summary"]["challenge"]["unmatched_passes"] / 20
    if audit:
        require(upper == data["upper_bound"], "changed pass rate")
    else:
        data.update(upper_bound=upper, seconds=round(time.monotonic() - start, 2))
        commit(REPORT, data)
    print("verified", REPORT.name, digest(REPORT), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--judge", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if not args.judge and not args.audit:
        print("sealed", seal(), flush=True)
    evaluate(args.audit)
