"""Single, precommitted policy on the fixed 20-problem challenge.

The reused challenge is regression evidence. No grouping labels, examples,
reranking or candidate execution feed the decoder. All generated programs
are judged in the existing browser worker, never on the host.
"""

import argparse

import torch

from . import program_actions_run as evaluation
from . import program_binder_run as base
from .compositional_trajectory_transfer import isolated
from .continual import digest
from .program_actions_run import hashed
from .program_binder_fit import RESULTS, ROOT, teaching
from .program_provenance import fingerprint
from .program_shape_fit import path
from .program_shape_run import predict, provenance


def materials(tag, prompts, info):
    model, report, saved = provenance(tag)
    base.check(info == saved["manifest"], "teaching drift")
    extra = (
        "program_shape_challenge.py",
        "program_shape_run.py",
        "program_actions_run.py",
        "induction_eval.py",
        "induction_audit.py",
        "induction_evidence.py",
        "code_challenge.py",
        "unseen_challenge.py",
        "code_oracles.py",
        "construct_eval.py",
        "wasm_judge.py",
        "compositional_trajectory_transfer.py",
    )
    return dict(
        policy="shape",
        model=digest(model),
        training=digest(report),
        sources={name: digest(ROOT / name) for name in (*base.FILES, *extra)},
        prompts=hashed(prompts),
    )


def artifacts(tag):
    return (
        path(tag, "_challenge_seal.json"),
        path(tag, "_challenge_receipt.json"),
        path(tag, "_challenge_details.json"),
        path(tag, "_challenge.json", RESULTS),
    )


def seal(tag, prompts, info):
    archive, receipt, details, final = artifacts(tag)
    if any(p.exists() for p in (archive, receipt, details, final)):
        raise FileExistsError("run exists")
    manifest = materials(tag, prompts, info)
    answers = predict(tag, "shape", prompts)
    base.check(len(answers) == len(prompts) == 20, "challenge size")
    base.check(materials(tag, prompts, info) == manifest, "model drift while generating")
    stamp = base.once(archive, dict(manifest=manifest, answers=answers))
    base.once(receipt, dict(seal=stamp, policy="shape"))
    print("sealed", tag, stamp, flush=True)


def verify(tag, prompts, info):
    archive, receipt, _, _ = artifacts(tag)
    stamp = digest(archive)
    base.check(base.load(receipt) == dict(seal=stamp, policy="shape"), "seal drift")
    frozen = base.load(archive)
    base.check(frozen["manifest"] == materials(tag, prompts, info), "changed materials")
    base.check(
        [a["question_sha256"] for a in frozen["answers"]] == [fingerprint(q) for q in prompts],
        "question drift",
    )
    return stamp, frozen


def judge(tag, train, info, tasks, prompts, audit):
    from .induction_audit import family

    _, _, details, report = artifacts(tag)
    if not audit and report.exists():
        raise FileExistsError("use audit to check a report")
    stamp, data = verify(tag, prompts, info)
    outputs = data["answers"]
    if audit:
        base.check(outputs == predict(tag, "shape", prompts), "non-reproducible prediction")
    # Construct expected outputs only after checking the complete submission.
    screen = base.TrainingScreen(train)
    sources = {s for _, s, _ in train}
    controls = {family(s) for s in sources | screen.normalized}
    base.check(None not in controls, "invalid training normalization")
    problems = evaluation.suite("challenge", tasks, sources)
    test_hash = hashed(problems)
    if not audit and not details.exists():
        rows = isolated(outputs, problems, screen, stamp)
        base.once(details, dict(seal=stamp, vectors=test_hash, rows=rows))
    verdict = base.load(details)
    base.check(verdict["seal"] == stamp and verdict["vectors"] == test_hash, "stale judgments")
    stats = evaluation.reviewed("challenge", outputs, problems, verdict["rows"], screen, controls)
    base.check(verify(tag, prompts, info)[0] == stamp, "seal changed during judgment")
    result = dict(
        protocol="Fixed reused challenge, single greedy policy. No execution feedback. "
        "Screens include prompt normalization and literal-erased program families. "
        "A pass over finite examples cannot certify algorithmic complexity or originality.",
        attempts=1,
        pyodide="0.27.7",
        complexity_checked=False,
        manifest=data["manifest"],
        seal=stamp,
        details=digest(details),
        vectors=test_hash,
        train_rows=len(train),
        stats=stats,
    )
    if audit:
        base.check(base.load(report) == result, "report drift")
    else:
        base.once(report, result)
    print("verified" if audit else "judged", tag, stats, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("step", choices=("seal", "judge", "audit"))
    cli.add_argument("tag")
    args = cli.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    train, info, _ = teaching()
    tasks = evaluation.groups()
    prompts = [q for q, _ in tasks["challenge"]]
    if args.step == "seal":
        seal(args.tag, prompts, info)
    else:
        judge(args.tag, train, info, tasks, prompts, args.step == "audit")
