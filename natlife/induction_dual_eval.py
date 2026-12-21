"""Compare the name-invariant decoder and a learned sequential mixture.

Lock one answer per version and per task before importing the grader.
There is no search against test cases, source retrieval, or ex post selection.
Only the project's original Pyodide judge may interpret a submitted program.
"""

import argparse
import json
import time

import torch

from .concept_train import ROOT
from .construct_decode import search
from .continual import digest
from .induction_decode import MicroWriter, Population, answer
from .induction_eval import SOURCES, cases, commit, public_statements, summarize
from .induction_mixture import load
from .program_provenance import fingerprint

FILES = (
    *SOURCES,
    "induction_sections.py",
    "induction_transfer.py",
    "induction_mixture.py",
    "induction_probe.py",
    "induction_dual_eval.py",
    "induction_audit.py",
    "program_model.py",
)
BRANCHES = ("transfer", "mixture")
WIDTH = 16
SEALED = ROOT / "results/induction_dual_sealed.json"
REPORT = ROOT / "results/induction_dual_evaluation.json"


def select(beam, table, label):
    # Neural beam is already in descending cumulative probability order.
    # Retain its first complete, statically viable answer. Never execute it.
    pool = Population()
    for text, ended in beam:
        pool.add(text, ended, label)
    stats = dict(beam=len(beam), duplicates=pool.duplicates, rejected=pool.rejected)
    result = answer(list(pool.members.values()), stats, table, beam[0])
    result[2].pop("score", None)
    result[2].pop("gap", None)
    return result


@torch.inference_mode()
def predict(stream, texts):
    memory, tables = stream.read(texts)
    apprentice = MicroWriter(stream.reader, stream.new)
    proposals = (search(apprentice, memory[7:14], WIDTH, 256), search(stream, memory, WIDTH, 256))
    for i, (text, table) in enumerate(zip(texts, tables, strict=True)):
        for branch, beams in zip(BRANCHES, proposals, strict=True):
            code, eos, diag = select(beams[i], table, branch)
            yield branch, dict(question_sha256=fingerprint(text), answer=code, eos=eos, diag=diag)


def manifest(info):
    return dict(
        training=info["training"],
        teacher=info["teacher"],
        transfer=info["reader"],
        pointer=info["pointer"],
        router=info["sha256"],
        threads=2,
        beam=WIDTH,
        challenge_seed=1729,
        pair_seed=4312,
        sources={k: digest(ROOT / k) for k in FILES},
    )


def seal():
    stream, info = load()
    expected = manifest(info)
    outputs = {branch: [] for branch in BRANCHES}
    start = time.monotonic()
    questions = public_statements()
    for j in range(0, len(questions), 4):
        for branch, item in predict(stream, questions[j : j + 4]):
            outputs[branch].append(item)
        print("generated", j + 4, round(time.monotonic() - start, 1), flush=True)
    if manifest(info) != expected:
        raise ValueError("changed model source")
    return commit(
        SEALED,
        dict(**expected, submissions=outputs, generation_seconds=round(time.monotonic() - start, 2)),
    )


def evaluate(audit=False):
    from .construct_eval import judge
    from .induction_audit import examine_cases, family, require
    from .induction_train import corpus
    from .program_provenance import Provenance, known

    start = time.monotonic()
    before = digest(SEALED)
    archive = json.loads(SEALED.read_text(encoding="utf8"))
    require(all(archive[k] == v for k, v in manifest(load()[1]).items()), "changed weights or source")
    train, held = corpus()
    require(
        archive["training"]
        == fingerprint(json.dumps([(p.source, p.statements) for p in train], ensure_ascii=False)),
        "changed training manifest",
    )
    prior = ROOT / "results/construct_blend.json"
    basis = digest(prior)
    reference = json.loads(prior.read_text(encoding="utf8"))
    require(
        basis
        == json.loads((ROOT / "results/construct_audit.json").read_text(encoding="utf8"))["verified"][
            "blend"
        ]["result"],
        "prior changed",
    )
    training = {p.source for p in train + held}
    origins = Provenance(known("n1_duplex"))
    controls = {family(s) for s in training}
    require(None not in controls, "invalid historical shape")
    suite = cases(training)
    expected = [fingerprint(q[1]) for q in suite]
    submissions = archive["submissions"]
    require(len(suite) == 68 and set(submissions) == set(BRANCHES), "changed dimensions")
    for rows in submissions.values():
        require([row["question_sha256"] for row in rows] == expected, "changed prompts")
    if audit:
        result = json.loads(REPORT.read_text(encoding="utf8"))
        require(
            result["source"] == before
            and result["baseline"] == basis
            and set(result["branches"]) == set(BRANCHES),
            "changed report",
        )
    else:
        result = dict(
            protocol="One frozen program per question and version. No outcome pooling. No complexity claim.",
            source=before,
            baseline=basis,
            branches={},
        )
    for key in BRANCHES:
        if audit:
            data = result["branches"][key]
        else:
            data = dict(summary={}, checks={})
            judge(submissions[key], data, suite, before)
        require(data["attempts"] == 1 and not data["complexity_checked"], "changed judgement")
        require(data["pyodide"] == "0.27.7" and data["source"] == before, "changed judge inputs")
        for tag, section, total in (("challenge", slice(0, 20), 1373), ("pairs", slice(20, None), 576)):
            rows = data["cases"][section]
            summary = summarize(rows, reference["cases"][section])
            checks = examine_cases(rows, submissions[key][section], suite[section], origins, controls)
            require(
                summary["samples"] == total
                and summary["unmatched_passes"] == checks.get("passed_without_origin_match", 0),
                "count or provenance disagreement",
            )
            print(key, tag, summary, checks, flush=True)
            if audit:
                require(
                    data["summary"][tag] == summary and data["checks"][tag] == checks, "changed counts"
                )
            else:
                data["summary"][tag] = summary
                data["checks"][tag] = checks
        upper = data["summary"]["challenge"]["unmatched_passes"] / 20
        if audit:
            require(upper == data["upper_bound"], "changed denominator")
        else:
            data["upper_bound"] = upper
            result["branches"][key] = data
            if key == BRANCHES[0]:
                commit(ROOT / "adapters/induction_dual_interim.json", result)
        require(digest(SEALED) == before, "submissions changed")
    if not audit:
        result["seconds"] = round(time.monotonic() - start, 2)
        commit(REPORT, result)
    print("verified", REPORT.name, digest(REPORT), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--judge", action="store_true")
    mode.add_argument("--audit", action="store_true")
    mode.add_argument("--generate", action="store_true")
    args = parser.parse_args()
    if not args.judge and not args.audit:
        print("sealed", seal(), flush=True)
    if not args.generate:
        evaluate(args.audit)
