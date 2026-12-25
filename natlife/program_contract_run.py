"""Seal all model variants before tests, then reuse the existing isolated judges.

python -B -m natlife.program_contract_run seal a --suite development
python -B -m natlife.program_contract_run judge a --suite development
python -B -m natlife.program_contract_run audit a --suite development

Use --suite challenge for the separate fixed regression. Each branch always
gets one attempt, with no submission pooling or execution feedback.
"""

from __future__ import annotations

import argparse

import torch

from . import program_actions_run as evaluation
from . import program_binder_run as base
from .continual import digest
from .program_actions_run import hashed
from .program_binder_fit import RESULTS, ROOT, metadata, teaching
from .program_contract import ContractWriter
from .program_contract_fit import path, sources
from .program_contract_labels import exposure
from .program_provenance import fingerprint

VARIANTS = ("contract", "memory_off", "contract_off")
CHALLENGE = (
    "induction_eval.py",
    "induction_audit.py",
    "induction_evidence.py",
    "code_challenge.py",
    "unseen_challenge.py",
    "code_oracles.py",
)


def provenance(tag):
    model, report = path(tag, ".pt"), path(tag, "_training.json", RESULTS)
    saved = base.load(report)
    base.check(
        saved["architecture"] == "contract" and saved["tag"] == tag, "unexpected run"
    )
    base.check(digest(model) == saved["sha256"], "weight drift")
    base.check(
        saved["extra_sources"] == sources()
        and saved["manifest"]["sources"] == metadata(),
        "source drift",
    )
    return model, report, saved


def writer(tag, variant="contract"):
    model, _, saved = provenance(tag)
    package = torch.load(model, weights_only=True, map_location="cpu")
    base.check(
        dict(**package.pop("report"), sha256=digest(model)) == saved, "metadata drift"
    )
    base.check(
        set(package) == {"vocab", "tags", "symbols", "edges", "options", "weights"},
        "unexpected model data",
    )
    decoder = ContractWriter(package, saved["factor_widths"], variant)
    base.check(
        sum(p.numel() for p in decoder.net.parameters()) == saved["parameters"],
        "parameter drift",
    )
    base.check(
        all(p.isfinite().all() for p in decoder.net.parameters()), "non-finite model"
    )
    return decoder


def predict(tag, variant, queries):
    return base.generate(writer(tag, variant), queries)


def materials(tag, suite, queries, info, identity):
    model, report, saved = provenance(tag)
    base.check(saved["manifest"] == info, "teaching drift")
    files = (
        *base.FILES,
        "program_contract_run.py",
        *(CHALLENGE if suite == "challenge" else ()),
    )
    return {
        "tag": tag,
        "suite": suite,
        "variants": list(VARIANTS),
        "model": digest(model),
        "training": digest(report),
        "queries": hashed(queries),
        "identity": identity,
        "exposure": saved["labels"]["exposure"],
        "sources": {n: digest(ROOT / n) for n in files},
    }


def artifacts(tag, suite):
    if suite not in ("development", "challenge"):
        raise ValueError("invalid suite")
    return (
        path(tag, f"_{suite}_seal.json"),
        path(tag, f"_{suite}_receipt.json"),
        path(tag, f"_{suite}.json", RESULTS),
    )


def seal(tag, suite, queries, info, identity):
    archive, receipt, report = artifacts(tag, suite)
    if any(p.exists() for p in (archive, receipt, report)):
        raise FileExistsError("run already sealed")
    manifest = materials(tag, suite, queries, info, identity)
    answers = {}
    for variant in VARIANTS:
        answers[variant] = predict(tag, variant, queries)
        base.check(len(answers[variant]) == len(queries), "missing answer")
        print("generated", variant, len(queries), flush=True)
    base.check(
        manifest == materials(tag, suite, queries, info, identity),
        "materials drift during generation",
    )
    stamp = base.once(archive, {"manifest": manifest, "answers": answers})
    base.once(receipt, {"seal": stamp, "suite": suite, "variants": list(VARIANTS)})
    print("sealed", stamp, flush=True)


def verify(tag, suite, queries, info, identity, audit=False):
    archive, receipt, _ = artifacts(tag, suite)
    stamp = digest(archive)
    base.check(
        base.load(receipt)
        == {"seal": stamp, "suite": suite, "variants": list(VARIANTS)},
        "receipt drift",
    )
    data = base.load(archive)
    base.check(
        data["manifest"] == materials(tag, suite, queries, info, identity),
        "materials drift",
    )
    base.check(list(data["answers"]) == list(VARIANTS), "variant drift")
    expected = [fingerprint(q) for q in queries]
    for variant, rows in data["answers"].items():
        base.check([r["question_sha256"] for r in rows] == expected, "prompt drift")
        base.check(
            all(
                set(r) == {"question_sha256", "diag", "answer"}
                and r["diag"]["mode"] == "program_" + variant
                for r in rows
            ),
            "unexpected model output",
        )
        if audit:
            base.check(rows == predict(tag, variant, queries), "regeneration drift")
    return stamp, data


def effect(on, off, groups, success):
    result = {}
    for a, b, group in zip(on, off, groups, strict=True):
        record = result.setdefault(
            group, {"total": 0, "changed": 0, "gained": 0, "lost": 0, "both": 0}
        )
        record["total"] += 1
        record["changed"] += int(a["answer"] != b["answer"])
        yes, no = success(a), success(b)
        record["gained"] += int(yes and not no)
        record["lost"] += int(no and not yes)
        record["both"] += int(yes and no)
    return result


def developmental(tag, stamp, data, cases, screen, audit):
    details, logs, vectors = base.judge_rows(
        "contract_" + tag, data, cases, screen, stamp, audit
    )
    metrics = {}
    viewed = {}
    for variant, answers in data["answers"].items():
        rows = [
            dict(details[i, item["answer"]], diag=item["diag"])
            for i, item in enumerate(answers)
        ]
        viewed[variant] = rows
        metrics[variant] = base.measure(cases, rows, screen)
    effects = {
        k: effect(
            viewed["contract"],
            viewed[k],
            [c.group for c in cases],
            lambda row: row["status"] == "small_cases_passed",
        )
        for k in VARIANTS[1:]
    }
    return {
        "models": metrics,
        "difference": effects,
        "vectors": vectors,
        "judgments": logs,
        "distinct_judgments": len(details),
    }


def challenge(tag, stamp, data, tasks, train, screen, audit):
    from .induction_audit import family

    taught = {src for _, src, _ in train}
    controls = {family(s) for s in taught | screen.normalized}
    base.check(None not in controls, "invalid training normalization")
    problems = evaluation.suite("challenge", tasks, taught)
    vectors = hashed(problems)
    metrics = {}
    results = {}
    logs = {}
    for variant, outputs in data["answers"].items():
        dest = path(tag, "_challenge_" + variant + "_details.json")
        if not audit and not dest.exists():
            rows = base.isolated(outputs, problems, screen, stamp)
            base.once(
                dest,
                {"seal": stamp, "vectors": vectors, "variant": variant, "rows": rows},
            )
        judged = base.load(dest)
        base.check(
            judged["seal"] == stamp
            and judged["vectors"] == vectors
            and judged["variant"] == variant,
            "stale judgments",
        )
        logs[variant] = digest(dest)
        results[variant] = judged["rows"]
        metrics[variant] = evaluation.reviewed(
            "challenge", outputs, problems, results[variant], screen, controls
        )

    def independent(row):
        return (
            row["status"] == "small_cases_passed"
            and not row["origin"]["overlap"]
            and family(row["answer"]) not in controls
        )

    effects = {
        k: effect(
            results["contract"],
            results[k],
            ["independent"] * len(problems),
            independent,
        )
        for k in VARIANTS[1:]
    }
    return {
        "models": metrics,
        "difference": effects,
        "vectors": vectors,
        "judgments": logs,
    }


def judge(tag, suite, queries, info, identity, train, items, audit):
    _, _, report = artifacts(tag, suite)
    if not audit and report.exists():
        raise FileExistsError("use audit")
    stamp, data = verify(tag, suite, queries, info, identity, audit)
    # All branches are frozen before any test vector is requested.
    additional = list(exposure(train))
    base.check(
        hashed(additional) == data["manifest"]["exposure"], "rewrite exposure drift"
    )
    screen = base.TrainingScreen([*train, *additional])
    if suite == "development":
        summary = developmental(tag, stamp, data, items, screen, audit)
    else:
        summary = challenge(tag, stamp, data, items, train, screen, audit)
    summary.update(
        protocol="Fixed regression. Per variant one greedy AST. No pooling. "
        "Independent challenge passes use the existing literal-erasure and overlap checks. "
        "Training exposure includes alternate wording. Development differences are raw passes.",
        attempts=1,
        pyodide="0.27.7",
        complexity_checked=False,
        manifest=data["manifest"],
        seal=stamp,
    )
    base.check(
        verify(tag, suite, queries, info, identity)[0] == stamp,
        "seal drift during judgment",
    )
    if audit:
        base.check(base.load(report) == summary, "report drift")
    else:
        base.once(report, summary)
    print("review", report.name, digest(report), summary["difference"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("step", choices=("seal", "judge", "audit"))
    cli.add_argument("tag")
    cli.add_argument(
        "--suite", choices=("development", "challenge"), default="development"
    )
    args = cli.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    train, info, partitions = teaching()
    if args.suite == "development":
        items = base.partition(train, partitions)
        queries = [c.question for c in items]
        identity = hashed([c.identity() for c in items])
        base.check(len(queries) == 414, "changed development size")
    else:
        items = evaluation.groups()
        queries = [q for q, _ in items["challenge"]]
        identity = hashed(queries)
        base.check(len(queries) == 20, "changed regression size")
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
