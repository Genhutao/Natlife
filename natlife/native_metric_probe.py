"""Live model generation on old and new address challenges.

No text, answer or exemplar enters any reader between a write and a read.
The evaluator supplies exactly one current utterance at a time and inspects
the decoded answer only after generation has finished.
"""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

import psutil
import torch

from .native_metric import load
from .native_metric_cases import cases, inputs
from .native_plastic import FLOOR, retention
from .native_revisit_probe import probes
from .native_trace_fit import REPORT, ROOT, digest, fingerprint, write_report
from .twin_probe import strict


def score(rows):
    known = [x for x in rows if x["expected"] is not None]
    missing = [x for x in rows if x["expected"] is None]
    return dict(
        known=len(known),
        exact=sum(strict(x["text"]) == x["expected"] for x in known),
        supported=sum(x["grounded"] and strict(x["text"]) == x["expected"] for x in known),
        missed=sum(not x["grounded"] for x in known),
        wrong_grounded=sum(x["grounded"] and strict(x["text"]) != x["expected"] for x in known),
        absent=len(missing),
        false=sum(x["grounded"] for x in missing),
        ungrounded_text=dict(Counter(x["text"] for x in missing if not x["grounded"])),
    )


def check(rt, queries):
    snapshot = rt.snapshot()
    rows = []
    for q, target in queries:
        raw = rt.generate(q)
        rows.append(
            dict(
                question=q,
                expected=target,
                **{k: raw[k] for k in ("text", "grounded", "action", "signal", "strength", "stop")},
            )
        )
    if any(not torch.equal(snapshot[k], v) for k, v in rt.snapshot().items()):
        raise RuntimeError("weights changed while reading")
    return dict(stats=score(rows), rows=rows)


def describe(receipts, rt):
    writes = [w for x in receipts for w in x["writes"]]
    _, fast, slow, _ = rt.columns()
    return dict(
        events=len(receipts),
        accepted=len(writes),
        reused=sum(w["reused"] for w in writes),
        conflicts=sum(w["conflict"] for w in writes),
        occupied=int((retention(fast, slow) >= FLOOR).sum()),
    )


def collect(rt, events, days=1):
    changes = []
    for step in range(days):
        if step:
            rt.advance(1)
        changes.extend(rt.write(s) for s in events)
    return describe(changes, rt)


def run_old(rt, ledger):
    results = {}
    for group, events, queries in probes():
        seen = {fingerprint(t) for t in events} | {fingerprint(q) for q, _ in queries}
        overlaps = {k: len(seen & v) for k, v in ledger.items()}
        if any(overlaps.values()):
            raise ValueError("old inputs in training", overlaps)
        rt.reset()
        gap = group.startswith("replacement")
        writes = collect(rt, events, 4 if gap else 1)
        if gap:
            rt.advance(24)
        report = check(rt, queries)
        results[group] = dict(writes=writes, overlap=overlaps, **report)
        print("legacy", group, writes, report["stats"], flush=True)
    return results


def run_pairs(original, models):
    rows = list(cases())
    events = lambda side: [r[side] for r in rows]

    def queries(*forms):
        return [(r[q], r[t] if t else None) for r in rows for q, t in forms]

    reports = {}
    a = ("ask", "a")
    b = ("contrast", "b")
    pairs = queries(a, b)

    def take(label, reader, qs, writes):
        result = check(reader, qs)
        reports[label] = dict(writes=writes, **result)
        print(label, writes, result["stats"], flush=True)

    # Reader and writer need not share a metric. W1/W2 remain compatible
    # and all runtime wrappers refer to the same isolated Adhara2.
    for name, writer in (("cosine", original), *models.items()):
        writer.reset()
        first = collect(writer, events("put"))
        single = writer.snapshot()
        take(name + "_absent", writer, queries(("contrast", None)), first)
        if name == "cosine":
            take("read_only_absent", models["metric"], queries(("contrast", None)), first)
        if name == "metric":
            take("write_only_absent", original, queries(("contrast", None)), first)
        both = collect(writer, events("second"))
        joined = writer.snapshot()
        take(name + "_both", writer, pairs, both)
        if name == "cosine":
            take("read_only_both", models["metric"], pairs, both)
        if name == "metric":
            take("write_only_both", original, pairs, both)
        take(name + "_rephrase", writer, queries(("changed", "a"), ("alternate", "b")), both)
        fix = collect(writer, events("fix"))
        take(name + "_revision", writer, queries(("ask", "z"), b), fix)
        writer.reset()
        other = collect(writer, events("second"))
        take(name + "_reverse_absent", writer, queries(("ask", None)), other)
        left = collect(writer, events("put"))
        take(name + "_reverse_both", writer, pairs, left)
        writer.restore(joined)
        for i in range(3):
            writer.advance(1)
            repeated = collect(writer, events("check") + events("other"))
        writer.advance(24)
        take(name + "_spaced", writer, pairs, repeated)
        writer.restore(single)
        writer.advance(24)
        take(name + "_forgotten", writer, queries(("ask", None)), first)
    return reports


@torch.no_grad()
def run(legacy=False):
    torch.set_num_interop_threads(1)
    start = monotonic()
    path = REPORT / ("native_metric_legacy.json" if legacy else "native_metric_pairs.json")
    if path.exists():
        raise FileExistsError(path)
    original, models, info, ledger = load()
    seal = original.fw.state_digest()
    protected = {fingerprint(t) for t in inputs()}
    overlap = {k: len(v & protected) for k, v in ledger.items()}
    if any(overlap.values()):
        raise ValueError("new inputs in training", overlap)
    if legacy:
        tests = run_old(models["metric"], ledger)
    else:
        tests = run_pairs(original, models)
    original.reset()
    if seal != original.fw.state_digest():
        raise RuntimeError("reset")
    sources = {
        k: digest(ROOT / k)
        for k in (
            Path(__file__).name,
            "native_metric.py",
            "native_metric_cases.py",
            "native_revisit_probe.py",
            "native_revisit.py",
            "native_evidence.py",
            "native_plastic.py",
            "native_trace_runtime.py",
            "twin_probe.py",
        )
    }
    write_report(
        path,
        dict(
            weights=info,
            overlap=overlap,
            sources=sources,
            cases=[] if legacy else list(cases()),
            tests=tests,
            reset_verified=True,
            threads=torch.get_num_threads(),
            peak_bytes=psutil.Process().memory_info().peak_wset,
            seconds=round(monotonic() - start, 2),
        ),
    )
    print("done", path.name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--legacy", action="store_true")
    run(**vars(p.parse_args()))
