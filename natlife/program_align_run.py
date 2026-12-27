"""Two sealed development regressions. Never choose an answer using execution."""

from __future__ import annotations

import argparse
from collections import Counter

from .program_align_fit import PARENT, ROOT, manifest, path
from .program_align_guard import configure, guard

SUITES = ("composition", "development")
BRANCHES = ("parent", "aligned")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def artifacts(tag, suite):
    if suite not in SUITES:
        raise ValueError("development regressions only")
    return (
        path(tag, f"_{suite}_seal.json"),
        path(tag, f"_{suite}_receipt.json"),
        path(tag, f"_{suite}.json", report=True),
    )


def load_writer(tag):
    import torch

    from .continual import digest
    from .program_align import AlignedWriter, Alignment
    from .program_binder_run import load
    from .program_repair_run import writer

    model = path(tag, ".pt")
    meta = load(path(tag, "_training.json", report=True))
    require(meta["tag"] == tag and meta["sha256"] == digest(model), "wrong checkpoint")
    require(meta["origin"] == manifest()[0], "training input drift")
    package = torch.load(model, weights_only=True, map_location="cpu")
    require(set(package) == {"report", "head"}, "unexpected inference contents")
    require({**package["report"], "sha256": digest(model)} == meta, "report drift")
    parent = writer(PARENT)
    head = Alignment(parent.tags, len(parent.symbols))
    head.load_state_dict(package["head"])
    require(
        all(torch.isfinite(x).all() for x in head.parameters()), "nonfinite pointer"
    )
    return AlignedWriter(parent, head, meta["strength"])


def materials(tag, suite, texts, identity):
    from .continual import digest
    from .program_actions_run import hashed
    from .program_repair_run import FILES

    return {
        "suite": suite,
        "queries": hashed(texts),
        "identity": identity,
        "branches": list(BRANCHES),
        "model": digest(path(tag, ".pt")),
        "training": digest(path(tag, "_training.json", report=True)),
        "sources": {
            name: digest(ROOT / name) for name in (*FILES, "program_align_run.py")
        },
    }


def predictions(tag, texts):
    from .program_provenance import fingerprint

    network = load_writer(tag)
    result = {branch: [] for branch in BRANCHES}
    for i in range(0, len(texts), 32):
        guard(256)
        batch = texts[i : i + 32]
        for branch in BRANCHES:
            rows = network.generate(batch, mode=branch)
            result[branch].extend(
                {"question_sha256": fingerprint(q), **r}
                for q, r in zip(batch, rows, strict=True)
            )
        print("generated", min(i + 32, len(texts)), "/", len(texts), flush=True)
    return result


def verify(tag, suite, texts, identity, audit=False):
    from .continual import digest
    from .program_binder_run import load
    from .program_provenance import fingerprint

    sealed, receipt, _ = artifacts(tag, suite)
    stamp = digest(sealed)
    require(
        load(receipt) == {"seal": stamp, "suite": suite, "branches": list(BRANCHES)},
        "receipt drift",
    )
    data = load(sealed)
    require(
        data["manifest"] == materials(tag, suite, texts, identity),
        "generation inputs changed",
    )
    answers = data["answers"]
    require(list(answers) == list(BRANCHES), "branch drift")
    for branch, rows in answers.items():
        for q, row in zip(texts, rows, strict=True):
            require(
                set(row) == {"question_sha256", "answer", "diag"},
                "unexpected submission fields",
            )
            require(row["question_sha256"] == fingerprint(q), "submission order drift")
            expected = (
                "program_align" if branch == "aligned" else "program_reason_revision"
            )
            require(row["diag"]["mode"] == expected, "branch changed")
    if audit:
        require(
            answers == predictions(tag, texts), "deterministic generation replay failed"
        )
    return stamp, data


def compare(rows, groups):
    changes = {}
    for label in dict.fromkeys(["all", *groups]):
        indices = [i for i, g in enumerate(groups) if label == "all" or g == label]
        pairs = [(rows["parent"][i], rows["aligned"][i]) for i in indices]
        both, gains, losses = 0, 0, 0
        for old, new in pairs:
            a, b = (r["status"] == "small_cases_passed" for r in (old, new))
            both += a and b
            gains += b and not a
            losses += a and not b
        changes[label] = {
            "questions": len(indices),
            "changed": sum(a["answer"] != b["answer"] for a, b in pairs),
            "both": both,
            "gained": gains,
            "lost": losses,
            "net": gains - losses,
            "passed_case_delta": sum(b["passed"] - a["passed"] for a, b in pairs),
            "statuses": {
                branch: dict(Counter(rows[branch][i]["status"] for i in indices))
                for branch in BRANCHES
            },
        }
    return changes


def isolated(tag, suite, stamp, answers, problems, screen, audit):
    """Only equivalent answers to the very same question share a worker decision."""
    from . import program_binder_run as base
    from .continual import digest
    from .program_actions_run import hashed
    from .program_provenance import fingerprint

    jobs = list(
        dict.fromkeys(
            (i, r["answer"]) for rows in answers.values() for i, r in enumerate(rows)
        )
    )
    lookup, logs = {}, {}
    vectors = hashed(problems)
    for start in range(0, len(jobs), base.CHUNK):
        group = jobs[start : start + base.CHUNK]
        filename = path(tag, f"_{suite}_part{start // base.CHUNK:03}.json")
        if not audit and not filename.exists():
            guard(768)
            submitted = [
                {"question_sha256": fingerprint(problems[i][1]), "answer": code}
                for i, code in group
            ]
            batch = [problems[i] for i, _ in group]
            judged = base.isolated(submitted, batch, screen, stamp)
            base.once(filename, {"seal": stamp, "vectors": vectors, "rows": judged})
        data = base.load(filename)
        require(
            data["seal"] == stamp and data["vectors"] == vectors, "changed judge inputs"
        )
        logs[filename.name] = digest(filename)
        for (i, code), row in zip(group, data["rows"], strict=True):
            q, prompt, tests, extra = problems[i]
            require(
                row["answer"] == code
                and row["submission"] == fingerprint(code)
                and row["question_sha256"] == fingerprint(prompt)
                and row["origin"] == screen.check(q, prompt, code)
                and row["total"] == len(tests)
                and 0 <= row["passed"] <= len(tests)
                and (row["status"] == "small_cases_passed")
                == (row["passed"] == len(tests))
                and row["static"] == base.clean(code)
                and all(row[k] == v for k, v in extra.items()),
                "invalid judgment",
            )
            lookup[i, code] = row
        print("verified", len(lookup), "/", len(jobs), flush=True)
    rows = {
        branch: [
            {**lookup[i, r["answer"]], "diag": r["diag"]} for i, r in enumerate(records)
        ]
        for branch, records in answers.items()
    }
    return rows, logs, vectors


def execute(tag, suite, stage):
    sealed, receipt, report = artifacts(tag, suite)
    require(stage in ("seal", "judge", "audit"), "invalid stage")
    from . import program_binder_run as base
    from . import program_reason_composition as paired
    from .program_repair_run import setup

    guard(512)
    texts, items, identity, train = setup(PARENT, suite)
    if stage == "seal":
        if any(f.exists() for f in (sealed, receipt, report)):
            raise FileExistsError("existing seal or report")
        saved = materials(tag, suite, texts, identity)
        answers = predictions(tag, texts)
        require(saved == materials(tag, suite, texts, identity), "writer drift")
        stamp = base.once(sealed, {"manifest": saved, "answers": answers})
        base.once(receipt, {"seal": stamp, "suite": suite, "branches": list(BRANCHES)})
        print("sealed", suite, stamp, len(texts), flush=True)
        return
    audit = stage == "audit"
    if not audit and report.exists():
        raise FileExistsError("already judged, use audit")
    stamp, data = verify(tag, suite, texts, identity, audit)
    # Test inputs and results first become accessible after the seal is verified.
    if suite == "composition":
        problems = paired.problems(texts, items)
        groups = [item[3]["group"] for item in problems]
    else:
        problems = base.tests_after_seal(items)
        groups = [item.group for item in items]
    screen = base.TrainingScreen(train)
    rows, logs, vectors = isolated(
        tag, suite, stamp, data["answers"], problems, screen, audit
    )
    metrics = {
        k: paired.metrics(v)
        if suite == "composition"
        else base.measure(items, v, screen)
        for k, v in rows.items()
    }
    summary = {
        "protocol": "Frozen fix1 and one pointer revision per question. No branch selection. "
        "Development regressions on finite inputs. No complexity claim.",
        "models": metrics,
        "changes": compare(rows, groups),
        "judgments": logs,
        "vectors": vectors,
        "seal": stamp,
        "manifest": data["manifest"],
        "attempts": 1,
        "pyodide": "0.27.7",
        "complexity_checked": False,
    }
    require(
        verify(tag, suite, texts, identity)[0] == stamp, "seal changed during scoring"
    )
    if audit:
        require(base.load(report) == summary, "summary drift")
    else:
        base.once(report, summary)
    print(stage, suite, summary["changes"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--suite", choices=SUITES)
    p.add_argument("--stage", choices=("seal", "judge", "audit"))
    a = p.parse_args()
    configure()
    for stage in [a.stage] if a.stage else ("seal", "judge", "audit"):
        for suite in [a.suite] if a.suite else SUITES:
            sealed, receipt, report = artifacts(a.tag, suite)
            if not a.stage and (
                (stage == "seal" and sealed.exists() and receipt.exists())
                or (stage == "judge" and report.exists())
            ):
                continue
            print(stage, suite, "free MiB", guard(), flush=True)
            execute(a.tag, suite, stage)
