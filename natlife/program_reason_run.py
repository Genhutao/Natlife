"""Freeze all branches before constructing vectors. Browser worker only.

python -B -m natlife.program_reason_run seal p1 --suite pilot
python -B -m natlife.program_reason_run judge p1 --suite pilot
python -B -m natlife.program_reason_run audit p1 --suite pilot
"""

from __future__ import annotations

import argparse
from itertools import accumulate
from random import Random

import torch

from . import program_actions_run as evaluation
from . import program_binder_run as base
from .continual import digest
from .induction_evidence import facts
from .program_actions_run import hashed
from .program_binder_fit import RESULTS, ROOT, teaching
from .program_contract_run import CHALLENGE, effect
from .program_provenance import fingerprint, structural
from .program_reason import VARIANTS, ReasonWriter
from .program_reason_course import plans, wording
from .program_reason_data import training
from .program_reason_fit import path, sources

FILES = ("program_reason_run.py", "program_contract_run.py", "induction_evidence.py")


def provenance(tag):
    model, report = path(tag, ".pt"), path(tag, "_training.json", RESULTS)
    saved = base.load(report)
    base.check(saved["architecture"] == "reason" and saved["tag"] == tag, "model drift")
    base.check(
        saved["sha256"] == digest(model) and saved["sources"] == sources(),
        "weight or source drift",
    )
    return model, report, saved


def writer(tag):
    model, _, report = provenance(tag)
    package = torch.load(model, map_location="cpu", weights_only=True)
    base.check(
        dict(**package.pop("report"), sha256=digest(model)) == report,
        "metadata mismatch",
    )
    base.check(
        set(package) == {"vocab", "tags", "symbols", "edges", "options", "weights"},
        "unexpected inference material",
    )
    result = ReasonWriter(
        package, report["factor_widths"], report["training"]["semantic_count"]
    )
    base.check(
        sum(p.numel() for p in result.net.parameters()) == report["parameters"],
        "parameter mismatch",
    )
    base.check(
        all(p.isfinite().all() for p in result.net.parameters()), "nonfinite parameters"
    )
    return result


def materials(tag, suite, queries, info, identity):
    model, report, saved = provenance(tag)
    base.check(
        saved["manifest"] == info and (suite == "pilot") == info["pilot"], "split drift"
    )
    files = (*base.FILES, *FILES, *(CHALLENGE if suite == "challenge" else ()))
    return {
        "suite": suite,
        "tag": tag,
        "queries": hashed(queries),
        "identity": identity,
        "model": digest(model),
        "training": digest(report),
        "variants": list(VARIANTS),
        "sources": {k: digest(ROOT / k) for k in files},
    }


def artifacts(tag, suite):
    if suite not in ("pilot", "development", "challenge"):
        raise ValueError("unexpected suite")
    return (
        path(tag, f"_{suite}_seal.json"),
        path(tag, f"_{suite}_receipt.json"),
        path(tag, f"_{suite}.json", RESULTS),
    )


def generate(tag, queries):
    model = writer(tag)
    return {
        variant: base.generate(model, queries, mode=variant) for variant in VARIANTS
    }


def seal(tag, suite, queries, info, identity):
    archive, receipt, report = artifacts(tag, suite)
    if any(f.exists() for f in (archive, receipt, report)):
        raise FileExistsError("run label already sealed")
    manifest = materials(tag, suite, queries, info, identity)
    output = generate(tag, queries)
    base.check(
        manifest == materials(tag, suite, queries, info, identity), "materials drift"
    )
    base.check(
        all(len(v) == len(queries) for v in output.values()), "missing submissions"
    )
    stamp = base.once(archive, {"manifest": manifest, "answers": output})
    base.once(receipt, {"suite": suite, "variants": list(VARIANTS), "seal": stamp})
    print("sealed", stamp, "questions", len(queries), flush=True)


def verify(tag, suite, queries, info, identity, audit=False):
    archive, receipt, _ = artifacts(tag, suite)
    stamp = digest(archive)
    base.check(
        base.load(receipt)
        == {"suite": suite, "variants": list(VARIANTS), "seal": stamp},
        "receipt drift",
    )
    data = base.load(archive)
    base.check(
        data["manifest"] == materials(tag, suite, queries, info, identity),
        "manifest drift",
    )
    base.check(list(data["answers"]) == list(VARIANTS), "variant drift")
    expected = [fingerprint(q) for q in queries]
    for variant, rows in data["answers"].items():
        base.check([r["question_sha256"] for r in rows] == expected, "question drift")
        base.check(
            all(
                set(r) == {"question_sha256", "answer", "diag"}
                and r["diag"]["mode"] == "program_reason_" + variant
                for r in rows
            ),
            "variant swap",
        )
    if audit:
        base.check(generate(tag, queries) == data["answers"], "replay mismatch")
    return stamp, data


def exercise_queries():
    keys = list(plans(True, reserve=True))
    return [wording(p, i % 3) for i, p in enumerate(keys)], keys


def exercise_cases(queries, keys):
    """Independent mathematical specification of the small pilot, only after seal."""
    rng = Random(270193)
    examples = [
        ([], 0),
        ([1], 1),
        ([-1, 0, 1], 0),
        ([2, 2, 1, 2, 1, 3, 0], 2),
        ([0] * 4, -2),
    ]
    for _ in range(35):
        examples.append(
            (
                [rng.randint(-8, 8) for _ in range(rng.randrange(1, 15))],
                rng.randint(-5, 5),
            )
        )
    suite = []
    for index, (q, (a, b, c, d)) in enumerate(zip(queries, keys, strict=True)):
        tests = []
        for xs, k in examples:
            series = (
                xs,
                [v - u for u, v in zip(xs, xs[1:])],
                list(accumulate(xs)),
                [xs[: j + 1].count(v) for j, v in enumerate(xs)],
                [u + v for u, v in zip(xs, xs[1:])],
            )[a]
            selected = [
                (v, v * v, abs(v))[c] for v in series if (v >= k, v < k, v != k)[b]
            ]
            expected = (
                sum(selected),
                max(selected, default=0),
                min(selected, default=0),
                selected,
            )[d]
            tests.append(([xs, k], expected))
        suite.append((q, q, tests, {"index": index, "group": "composition"}))
    return suite


def paired_effects(rows, groups, success):
    return {
        "revision_vs_draft": effect(rows["revision"], rows["draft"], groups, success),
        "draft_vs_plan_off": effect(rows["draft"], rows["plan_off"], groups, success),
        "revision_vs_plan_off": effect(
            rows["revision"], rows["plan_off"], groups, success
        ),
    }


def isolated_rows(tag, suite, stamp, answers, problems, screen, audit):
    # Identical submissions for the same question share a judgment, never a score
    # across questions. Judges receive only sealed text, not a choice of programs.
    jobs = list(
        dict.fromkeys(
            (i, r["answer"])
            for branch in answers.values()
            for i, r in enumerate(branch)
        )
    )
    lookup = {}
    logs = {}
    vectors = hashed(problems)
    for start in range(0, len(jobs), base.CHUNK):
        segment = jobs[start : start + base.CHUNK]
        path_out = path(tag, f"_{suite}_part{start // base.CHUNK:03}.json")
        if not audit and not path_out.exists():
            prompts = [
                {"question_sha256": fingerprint(problems[i][1]), "answer": code}
                for i, code in segment
            ]
            tests = [problems[i] for i, _ in segment]
            rows = base.isolated(prompts, tests, screen, stamp)
            base.once(path_out, {"seal": stamp, "vectors": vectors, "rows": rows})
        data = base.load(path_out)
        base.check(
            data["vectors"] == vectors and data["seal"] == stamp, "judgment drift"
        )
        logs[path_out.name] = digest(path_out)
        for (i, code), record in zip(segment, data["rows"], strict=True):
            q, prompt, tests, extra = problems[i]
            base.check(
                record["answer"] == code
                and record["question_sha256"] == fingerprint(prompt)
                and record["origin"] == screen.check(q, prompt, code)
                and record["submission"] == fingerprint(code)
                and record["static"] == base.clean(code)
                and record["total"] == len(tests)
                and all(record[k] == v for k, v in extra.items()),
                "submission drift",
            )
            lookup[i, code] = record
        print("verified", len(lookup), "/", len(jobs), flush=True)
    rows = {
        k: [
            dict(lookup[i, item["answer"]], diag=item["diag"])
            for i, item in enumerate(branch)
        ]
        for k, branch in answers.items()
    }
    return rows, logs, vectors


def assess(tag, suite, stamp, data, queries, items, train, audit):
    from .induction_audit import family

    screen = base.TrainingScreen(train)
    taught = {s for _, s, _ in train}
    controls = {family(s) for s in taught | screen.normalized}
    base.check(None not in controls, "invalid course shape")
    if suite == "development":
        problems = base.tests_after_seal(items)
    elif suite == "challenge":
        problems = evaluation.suite("challenge", items, taught)
    else:
        problems = exercise_cases(queries, items)
    views, logs, vectors = isolated_rows(
        tag, suite, stamp, data["answers"], problems, screen, audit
    )
    metrics = {}
    for variant, rows in views.items():
        if suite == "development":
            stats = base.measure(items, rows, screen)
        elif suite == "challenge":
            stats = evaluation.reviewed(
                "challenge", data["answers"][variant], problems, rows, screen, controls
            )
        else:
            stats = facts(rows, len(items), 40 * len(items))
        metrics[variant] = stats

    def success(row):
        if row["status"] != "small_cases_passed":
            return False
        if suite == "challenge":
            return (
                not row["origin"]["overlap"] and family(row["answer"]) not in controls
            )
        return True

    groups = (
        [item.group for item in items]
        if suite == "development"
        else [suite] * len(queries)
    )
    return {
        "models": metrics,
        "difference": paired_effects(views, groups, success),
        "judgments": logs,
        "vectors": vectors,
    }


def judge(tag, suite, queries, info, identity, train, items, audit=False):
    _, _, report = artifacts(tag, suite)
    if not audit and report.exists():
        raise FileExistsError("use audit")
    stamp, data = verify(tag, suite, queries, info, identity, audit)
    summary = assess(tag, suite, stamp, data, queries, items, train, audit)
    summary.update(
        protocol="Each method emits one sealed answer. Revision uses one internal draft and no "
        "execution feedback. No pooling. Challenge differences count independent new shapes. "
        "Pilot and development differences count functional passes. Tests cannot certify complexity.",
        attempts=1,
        pyodide="0.27.7",
        complexity_checked=False,
        seal=stamp,
        manifest=data["manifest"],
    )
    base.check(
        verify(tag, suite, queries, info, identity)[0] == stamp,
        "seal changed during scoring",
    )
    if audit:
        base.check(base.load(report) == summary, "summary drift")
    else:
        base.once(report, summary)
    print("verified", report.name, digest(report), summary["difference"], flush=True)


def setup(suite):
    train, info = training(suite == "pilot")
    if suite == "pilot":
        queries, items = exercise_queries()
        identity = hashed(items)
    elif suite == "development":
        old, base_info, parts = teaching()
        base.check(base_info == info["inherited"], "base split drift")
        items = base.partition(old, parts)
        base.check(
            not {structural(s) for _, s, _ in train}.intersection(
                structural(c.reference) for c in items
            ),
            "development exposure",
        )
        queries = [c.question for c in items]
        identity = hashed([c.identity() for c in items])
    else:
        items = evaluation.groups()
        queries = [q for q, _ in items["challenge"]]
        base.check(len(queries) == 20, "wrong challenge size")
        identity = hashed(queries)
    base.check(len(set(queries)) == len(queries), "duplicate questions")
    base.check(
        not set(queries).intersection(q for q, _, _ in train), "raw question exposure"
    )
    return train, info, queries, items, identity


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("step", choices=("seal", "judge", "audit"))
    cli.add_argument("tag")
    cli.add_argument(
        "--suite", choices=("pilot", "development", "challenge"), required=True
    )
    args = cli.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    train, info, queries, items, identity = setup(args.suite)
    if args.step == "seal":
        seal(args.tag, args.suite, queries, info, identity)
    else:
        judge(
            args.tag,
            args.suite,
            queries,
            info,
            identity,
            train,
            items,
            args.step == "audit",
        )
