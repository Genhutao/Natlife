"""Audit the complete historical development groups independently of ordered tests."""

from __future__ import annotations

import argparse

import torch

from .construct_eval import clean
from .continual import digest
from .program_actions_run import hashed
from .program_binder_fit import RESULTS, ROOT, path, teaching
from .program_binder_run import (
    CHUNK, TrainingScreen, check, load, measure, once, partition, tests_after_seal, verify,
)
from .program_provenance import fingerprint


def audit_history(labels, audit):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    train, info, raw = teaching()
    problems = partition(train, raw)
    cases = [c for c in problems if c.plan is None]
    check(len(cases) == 56 and problems[:56] == cases, "changed historical coverage")
    screen = TrainingScreen(train)
    report = dict(
        protocol="Entire historical development subset from sealed runs. No ordered judgments counted. "
        "Groups overlap, as original and reworded versions share tests. Only one answer per branch.",
        code=digest(ROOT / "program_binder_historical.py"),
        pyodide="0.27.7", complexity_checked=False, attempts=1, sources={}, models={},
    )
    for label in labels:
        tags = load(path(label + "_receipt", ".json"))["tags"]
        stamp, frozen = verify(label, problems, info, tags)
        suite = tests_after_seal(problems)
        vectors = hashed(suite)
        part_hashes, details = {}, {}
        required = list(dict.fromkeys(
            (i, rows[i]["answer"]) for i in range(len(cases)) for rows in frozen["answers"].values()
        ))
        for offset in range(0, len(required), CHUNK):
            file = path(f"{label}_part{offset // CHUNK:03}", ".json")
            part = load(file)
            check(part["seal"] == stamp and part["vectors"] == vectors, "stale judgment")
            part_hashes[file.name] = digest(file)
            keys = required[offset : offset + CHUNK]
            for (i, answer), row in zip(keys, part["rows"][:len(keys)], strict=True):
                query, prompt, tests, meta = suite[i]
                check(
                    row["submission"] == fingerprint(answer) and row["answer"] == answer
                    and row["question_sha256"] == fingerprint(prompt)
                    and row["static"] == clean(answer) and row["total"] == len(tests)
                    and 0 <= row["passed"] <= row["total"]
                    and (row["status"] == "small_cases_passed") == (row["passed"] == row["total"])
                    and row["origin"] == screen.check(query, prompt, answer)
                    and all(row[k] == v for k, v in meta.items()), "historical receipt drift",
                )
                details[i, answer] = row
        report["sources"][label] = dict(
            seal=stamp, vectors=vectors, receipts=part_hashes, models=frozen["manifest"]["weights"],
        )
        for tag, outputs in frozen["answers"].items():
            check(tag not in report["models"], "duplicate model")
            rows = [dict(details[i, item["answer"]], diag=item["diag"]) for i, item in enumerate(outputs[:56])]
            score = measure(cases, rows, screen)
            score["pairs"].pop("ordered")
            report["models"][tag] = score
            print(tag, score["groups"]["historical_pilot"], score["pairs"], flush=True)
    file = path("historical", ".json", RESULTS)
    if audit:
        check(load(file) == report, "historical summary drift")
    else:
        once(file, report)
    print("historical", digest(file), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("labels", nargs="+")
    parser.add_argument("--audit", action="store_true")
    audit_history(**vars(parser.parse_args()))

