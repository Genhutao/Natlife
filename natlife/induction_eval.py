"""Two frozen models, one answer per model per question, original offline judge.

Seal *both* predictions before any call to a judge or prior result comparison.
Outcomes are reported separately. Combining their successes after the fact is
explicitly outside this protocol. No untrusted code runs in the host Python.
"""

import argparse
import json
import time
from collections import Counter
from random import Random

import torch

from .concept_train import ROOT
from .continual import digest
from .induction_decode import load_composer
from .program_provenance import fingerprint

LABELS = ("standalone", "combined")
SOURCES = (
    "induction_codec.py",
    "induction_model.py",
    "induction_train.py",
    "induction_interface.py",
    "induction_rank.py",
    "induction_weave.py",
    "induction_decode.py",
    "induction_eval.py",
    "construct_decode.py",
    "construct_flow.py",
    "construct_structure.py",
    "construct_eval.py",
    "construct_projection.py",
    "program_provenance.py",
    "wasm_judge.py",
)
SEALED = ROOT / "results/induction_sealed.json"
REPORT = ROOT / "results/induction_evaluation.json"


def commit(path, data):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    tmp.replace(path)
    return digest(path)


def public_statements():
    from .code_challenge import TASKS, prompt
    from .paired_programs import examples
    from .unseen_challenge import TASKS as new

    rng = Random(4312)
    challenge = [prompt(q) for q in list(TASKS) + list(new)]
    pairs = [r.questions[rng.randrange(len(r.questions))] for r in examples() if r.heldout]
    if (len(challenge), len(pairs)) != (20, 48):
        raise ValueError("suite dimensions")
    return challenge + pairs


def seal():
    model, meta = load_composer()
    statements = public_statements()
    stats = dict(
        **meta,
        challenge_seed=1729,
        pair_seed=4312,
        beam=model.width,
        threads=2,
        sources={path: digest(ROOT / path) for path in SOURCES},
        submissions={label: [] for label in LABELS},
    )
    start = time.monotonic()
    for j in range(0, len(statements), 4):
        texts = statements[j : j + 4]
        for q, picks in zip(texts, model.generate(texts), strict=True):
            for name, (answer, eos, diag) in zip(LABELS, picks, strict=True):
                stats["submissions"][name].append(
                    dict(question_sha256=fingerprint(q), answer=answer, eos=eos, diag=diag)
                )
        print("generated", j + len(texts), round(time.monotonic() - start, 1), flush=True)
    stats["generation_seconds"] = round(time.monotonic() - start, 2)
    return commit(SEALED, stats)


def verify(record):
    # The training statements and internal verification questions belong
    # to the same historical stream. Screen all of it conservatively.
    from .construct_decode import load_construct
    from .induction_rank import checkpoint
    from .induction_train import corpus

    if record["sources"] != {name: digest(ROOT / name) for name in SOURCES}:
        raise ValueError("file change after seal")
    if (record["challenge_seed"], record["pair_seed"]) != (1729, 4312):
        raise ValueError("seed mismatch")
    parent = load_construct()[1]
    if (record["prior_stream"], record["previous"]) != (parent["stream"], parent["sha256"]):
        raise ValueError("parent changed")
    for label, stem in (("weights", "rater"), ("interface", "interface"), ("writer", "writer")):
        _, info = checkpoint(stem)
        if info["sha256"] != record[label] or info["training"] != record["training"]:
            raise ValueError("unknown weights or corpus")
    training, held = corpus()
    if record["training"] != fingerprint(
        json.dumps([(p.source, p.statements) for p in training], ensure_ascii=False)
    ):
        raise ValueError("changed verified training manifest")
    return {p.source for p in training + held}


def cases(known):
    from .code_challenge import TASKS, prompt
    from .code_oracles import examples as original
    from .paired_programs import examples as pairs
    from .paired_verify import fingerprint as corpus_hash
    from .unseen_challenge import TASKS as fresh
    from .unseen_challenge import examples as new

    tasks = [
        (q, prompt(q), list(make(i, seed=1729)), dict(group=group, index=i))
        for group, questions, make in (("original", TASKS, original), ("held_out", fresh, new))
        for i, q in enumerate(questions)
    ]
    verified = json.loads((ROOT / "results/paired_corpus.json").read_text(encoding="utf8"))
    rows = list(pairs())
    if verified["sha256"] != corpus_hash(rows) or verified["failures"]:
        raise ValueError("unverified pairs")
    rng = Random(4312)
    for i, row in enumerate(r for r in rows if r.heldout):
        if row.source in known:
            raise ValueError("held-out source already seen")
        pick = rng.randrange(len(row.questions))
        text = row.questions[pick]
        tasks.append(
            (text, text, row.cases, dict(group="pairs", index=i, family=row.family, selected=pick))
        )
    if len(tasks) != 68:
        raise ValueError("invalid suite count")
    return tasks


def compare(previous, now):
    regained = lost = changed = 0
    for a, b in zip(previous, now, strict=True):
        if a["question_sha256"] != b["question_sha256"] or a["total"] != b["total"]:
            raise ValueError("comparison mismatch")
        first = a["status"] == "small_cases_passed"
        last = b["status"] == "small_cases_passed"
        regained += int(last and not first)
        lost += int(first and not last)
        changed += int(b["submission"] != a["submission"])
    return dict(
        different=changed,
        won=regained,
        lost=lost,
        delta_samples=sum(r["passed"] - l["passed"] for l, r in zip(previous, now, strict=True)),
    )


def summarize(rows, prior):
    from .construct_eval import summary

    stats = summary(rows)
    stats["origins"] = Counter(row["diag"]["chosen"] for row in rows)
    stats["joined_candidates"] = sum(row["diag"].get("added", 0) for row in rows)
    stats["baseline_change"] = compare(prior, rows)
    stats["runtime_errors"] = Counter(
        row.get("counterexample", {}).get("observed", {}).get("error", "unknown")
        for row in rows
        if row["status"] == "runtime"
    )
    return stats


def evaluate():
    from .construct_eval import judge

    before = digest(SEALED)
    record = json.loads(SEALED.read_text(encoding="utf8"))
    training = verify(record)
    suite = cases(training)
    prior = ROOT / "results/construct_blend.json"
    previous = json.loads(prior.read_text(encoding="utf8"))
    audit = json.loads((ROOT / "results/construct_audit.json").read_text(encoding="utf8"))
    if digest(prior) != audit["verified"]["blend"]["result"]:
        raise ValueError("prior data changed")
    stats = dict(
        source=before,
        baseline=digest(prior),
        protocol="One program per question per frozen version. No post-hoc selection. No asymptotic complexity claim.",
        branches={},
    )
    start = time.monotonic()
    for label in LABELS:
        data = {}
        judge(record["submissions"][label], data, suite, before)
        data["summary"] = {}
        for name, part in (("challenge", slice(0, 20)), ("pairs", slice(20, None))):
            by = summarize(data["cases"][part], previous["cases"][part])
            data["summary"][name] = by
            print(label, name, dict(by), flush=True)
        data["upper_bound"] = data["summary"]["challenge"]["unmatched_passes"] / 20
        stats["branches"][label] = data
        if digest(SEALED) != before:
            raise ValueError("changed submission")
        if label == LABELS[0]:
            # Keep expensive WASM results if the independent second run is interrupted.
            commit(ROOT / "adapters/induction_interim.json", stats)
    stats["seconds"] = round(time.monotonic() - start, 2)
    commit(REPORT, stats)
    print("saved", REPORT.name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--generate", action="store_true")
    mode.add_argument("--judge", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if not args.judge:
        print("sealed", seal(), flush=True)
    if not args.generate:
        evaluate()
