"""Reconstruct the sealed report byte for byte, including tuple-valued labels.

The original runner compares Python tuples in the failure rows to JSON lists.
Keep that runner and its sealed digest untouched. No candidate is executed here.
"""

from . import program_default_run as before
from .continual import digest
from .program_fold_audit import verify_bytes
from .program_semantic_fit import check, stamped


def audit():
    before.setup()
    engine = before.worker()
    texts, labels, bound = before.items()
    info = before.manifest(engine, texts)
    stamp = digest(before.SEAL)
    data = before.protocol.load(before.SEAL)
    check(
        data["manifest"] == info
        and before.protocol.load(before.RECEIPT) == dict(manifest=stamped(info), seal=stamp),
        "receipt drift",
    )
    outs = data["outputs"]
    check(outs == before.generate(texts), "generation drift")
    rows, logs, suite, peak = before.execute(engine, stamp, texts, labels, bound, outs, True)
    result = before.summarize(outs, labels, bound, rows)
    check(info == before.manifest(engine, texts) and stamp == digest(before.SEAL), "execution drift")
    report = dict(
        scope="Existing graph development suites. Reused constraints, no independent difficulty or complexity credit.",
        attempts=1,
        manifest=info,
        complexity_checked=False,
        seal=stamp,
        labels=stamped(labels),
        submissions=stamped(outs),
        judgments=logs,
        vectors=suite,
        distinct_jobs=len(rows),
        sampled_mib=peak,
        results=result,
    )
    verify_bytes(report, before.REPORT)
    print("verified", digest(before.REPORT), flush=True)


if __name__ == "__main__":
    audit()
