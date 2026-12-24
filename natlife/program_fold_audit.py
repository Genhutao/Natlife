"""Replay the frozen judge and compare the exact UTF-8 report including failures.

The original in-memory comparison compares failure tuples to JSON arrays. We
retain that source byte-for-byte because its digest is part of the receipt.
Do not regenerate a seal, execute any candidate or update a file here.
"""

import json

from . import program_fold_run as before
from .continual import digest
from .program_semantic_fit import check, stamped


def verify_bytes(report, path):
    expected = (
        (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        .replace("\n", "\r\n" if b"\r\n" in path.read_bytes() else "\n")
        .encode("utf8")
    )
    check(expected == path.read_bytes(), "report drift")


def audit():
    before.setup()
    engine = before.worker()
    labels, texts = before.collection()
    stamp, info, outputs = before.verify(engine, texts)
    rows, logs, suite, peak = before.execute(engine, stamp, labels, texts, outputs, True)
    result = before.summarize(labels, outputs, rows)
    check(
        before.manifest(engine, texts) == info and digest(before.SEAL) == stamp,
        "changed after execution",
    )
    data = dict(
        scope="Development transfer. Same-author prompts, shared base graph programs. No non-additive graph demonstration. Not an independent hard-programming score.",
        manifest=info,
        attempts=1,
        complexity_checked=False,
        labels=stamped(labels),
        seal=stamp,
        vectors=suite,
        judgments=logs,
        submissions=stamped(outputs),
        sampled_mib=peak,
        distinct_jobs=len(rows),
        results=result,
    )
    verify_bytes(data, before.REPORT)
    print("audit OK", digest(before.REPORT), flush=True)


if __name__ == "__main__":
    audit()
