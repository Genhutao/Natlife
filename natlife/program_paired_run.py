"""Sealed diagnostic of balanced language training with the original isolated judge."""

import argparse
from pathlib import Path

import torch

from . import program_general_run as protocol
from .continual import digest
from .program_general import Generator
from .program_paired_fit import MODEL, PARENT, metadata, setup, teaching
from .program_paired_fit import REPORT as FIT
from .program_semantic_fit import RESULTS, STORE, check, stamped

SEAL = STORE / "program_paired_seal.json"
RECEIPT = STORE / "program_paired_receipt.json"
REPORT = RESULTS / "program_paired_execution.json"


def manifest(texts, engine):
    parent = protocol.manifest(texts, engine)
    fit = protocol.load(FIT)
    check(
        fit["source"] == metadata()
        and fit["weights"] == digest(MODEL)
        and fit["parent"] == digest(PARENT)
        and fit["base_training"] == parent["training"]
        and fit["text"] == stamped(teaching()),
        "training drift",
    )
    return dict(
        parent=parent,
        training=digest(FIT),
        weights=digest(MODEL),
        reader=metadata(),
        execution=digest(Path(__file__)),
        branches=["local", "suffix"],
    )


def generate(texts):
    package = torch.load(MODEL, weights_only=True, map_location="cpu")
    parent = torch.load(PARENT, weights_only=True, map_location="cpu")

    # Writers must be unchanged; no task-specific interventions.
    def identical(a, b):
        if type(a) is not type(b):
            return False
        if torch.is_tensor(a):
            return a.dtype == b.dtype and torch.equal(a, b)
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(identical(a[k], b[k]) for k in a)
        if isinstance(a, (tuple, list)):
            return len(a) == len(b) and all(identical(u, v) for u, v in zip(a, b, strict=True))
        return a == b

    check(
        identical(
            {k: v for k, v in package.items() if k != "local"},
            {k: v for k, v in parent.items() if k != "local"},
        ),
        "unexpected writer change",
    )
    outputs = {}
    for name in ("local", "suffix"):
        model = Generator(package, name)
        outputs[name] = []
        for q in texts:
            program, fields = model.generate(q)
            outputs[name].append(
                dict(question_sha256=protocol.fingerprint(q), answer=program, fields=fields)
            )
    return outputs


def screen(texts):
    origin = protocol.screen(texts)
    # All training programs already appear in the parent screen. These
    # additional single-clause labels never carry training implementations.
    support = protocol.training_data()[0][0][1]
    extra = protocol.TrainingScreen([(q, support, "paired") for q, v in teaching()])
    check(not any(extra.check(q, q, "")["overlap"] for q in texts), "new prompt overlap")
    return origin


def execute(stamp, texts, submissions, origin, engine, audit):
    tests = protocol.vectors()
    check(
        len(tests) == len(texts) and len({stamped([x for x, y in t]) for t in tests}) == 1, "suite drift"
    )
    suite = stamped(tests)
    jobs = list(
        dict.fromkeys((i, s["answer"]) for rows in submissions.values() for i, s in enumerate(rows))
    )
    results, logs = {}, {}
    for index in range(0, len(jobs), protocol.CHUNK):
        batch = jobs[index : index + protocol.CHUNK]
        path = STORE / f"program_paired_judgment_{index:03d}.json"
        if not audit and not path.exists():
            protocol.judge_chunk(path, stamp, suite, batch, tests, texts, origin, engine)
        part = protocol.load(path)
        check(part["seal"] == stamp and part["suite"] == suite, "receipt drift")
        logs[path.name] = digest(path)
        for key, row in zip(batch, part["rows"], strict=True):
            protocol.validate(row, key, texts, tests, origin)
            results[key] = row
        print("verified", len(results), "of", len(jobs), flush=True)
    return results, logs, suite


def main(step):
    setup()
    engine = protocol.worker()
    texts = protocol.questions()
    info = manifest(texts, engine)
    if step == "all":
        check(not (SEAL.exists() or RECEIPT.exists() or REPORT.exists()), "already sealed")
        outputs = generate(texts)
        check(manifest(texts, engine) == info, "changed before seal")
        stamp = protocol.save_new(SEAL, dict(manifest=info, answers=outputs))
        protocol.save_new(RECEIPT, dict(seal=stamp, manifest=stamped(info)))
    stamp = digest(SEAL)
    frozen = protocol.load(SEAL)
    check(protocol.load(RECEIPT) == dict(seal=stamp, manifest=stamped(info)), "receipt")
    check(frozen["manifest"] == info and frozen["answers"] == generate(texts), "changed program")
    audit = step == "audit"
    check(audit or not REPORT.exists(), "report already present")
    outputs = frozen["answers"]
    verdicts, logs, suite = execute(stamp, texts, outputs, screen(texts), engine, audit)
    groups = {}
    n = len(protocol.AUTHOR)
    for name, start, labels in (
        ("other_author", 0, protocol.LABELS[:n]),
        ("recombined", n, protocol.PRODUCTS),
    ):
        groups[name] = {
            key: protocol.summary(rows, verdicts, start, labels) for key, rows in outputs.items()
        }
        print(name, {k: v["screened"] for k, v in groups[name].items()}, flush=True)
    check(stamp == digest(SEAL) and info == manifest(texts, engine), "changed during judgment")
    report = dict(
        scope="Diagnostic reuse, supervised clauses only. Not the independent hard score.",
        attempts=1,
        complexity_checked=False,
        manifest=info,
        seal=stamp,
        submissions=stamped(outputs),
        distinct_jobs=len(verdicts),
        vectors=suite,
        judgments=logs,
        groups=groups,
    )
    if audit:
        check(report == protocol.load(REPORT), "report drift")
    else:
        protocol.save_new(REPORT, report)
    print("OK", digest(REPORT), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("all", "judge", "audit"))
    main(parser.parse_args().step)
