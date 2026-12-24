"""Run separate pre-declared scenes after each evidential update.

The question, evidence-replacement and distractor conditions operate
on cloned states. Labels are used to score the generated text only.
"""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

import torch

from .native_confirm_cases import inputs, scenes, withdrawals
from .native_evidence import load
from .native_evidence_probe import inventory
from .native_trace_fit import REPORT, ROOT, digest, fingerprint, write_report
from .twin_probe import strict


def assess(rt, data, question, value):
    rows = []
    before = rt.snapshot()
    for record in data:
        answer = rt.generate(record[question])
        rows.append(dict(question=record[question], reply=answer))
    if any(not torch.equal(before[k], v) for k, v in rt.snapshot().items()):
        raise RuntimeError("read drift")
    stats = inventory([r["reply"] for r in rows])
    if value is not None:
        for row, record in zip(rows, data, strict=True):
            row["expected"] = record[value]
            row["correct"] = strict(row["reply"]["text"]) == row["expected"]
        stats.update(correct=sum(r["correct"] for r in rows))
    return dict(rows=rows, stats=stats)


def disturbed(rt, initial, data):
    controls = list(withdrawals())
    results = []
    for i, (kind, text) in enumerate(controls):
        rt.restore(initial)
        write = rt.write(text)
        changed = any(not torch.equal(initial[k], v) for k, v in rt.snapshot().items())
        record = data[i // 6]
        if kind != controls[i % 6][0] or record[0] not in text:
            raise RuntimeError("control order")
        reply = rt.generate(record[6])
        results.append(
            dict(
                kind=kind,
                text=text,
                changed=changed,
                receipt=write,
                reply=reply,
                correct=strict(reply["text"]) == record[1],
            )
        )
    return dict(
        n=len(results),
        changes=sum(row["changed"] for row in results),
        errors=dict(Counter(row["kind"] for row in results if row["changed"])),
        correct=sum(row["correct"] for row in results),
        rows=results,
    )


@torch.no_grad()
def run(name):
    rt, info, ledger = load(name)
    t = monotonic()
    path = REPORT / (name + "_extension.json")
    if path.exists():
        raise FileExistsError(path)
    material = {fingerprint(x) for x in inputs()}
    overlap = {k: len(h & material) for k, h in ledger.items()}
    if any(overlap.values()):
        raise ValueError("new material in training")
    init = rt.fw.state_digest()
    data = list(scenes())
    rt.reset()
    receipts = [rt.write(row[3]) for row in data]
    initial = rt.snapshot()
    evaluations = {}
    for key, col, target in (("immediate", 6, 1), ("indirect", 7, 1), ("missing", 8, None)):
        evaluations[key] = assess(rt, data, col, target)
        print(key, evaluations[key]["stats"], flush=True)
    for days in ("one", "repeat", "varied"):
        rt.restore(initial)
        notes = []
        if days != "one":
            for i in range(3):
                rt.advance(1)
                notes.append([rt.write(row[3 if days == "repeat" else 4]) for row in data])
        rt.advance(24)
        row = assess(rt, data, 6, 1)
        evaluations[days] = dict(**row, confirmation=notes)
        print(days, row["stats"], flush=True)
    rt.restore(initial)
    corrections = [rt.write(row[5]) for row in data]
    edited = assess(rt, data, 6, 2)
    evaluations["corrected"] = dict(**edited, confirmation=corrections)
    print("corrected", edited["stats"], flush=True)
    test = disturbed(rt, initial, data)
    print("disturb", test["changes"], test["errors"], test["correct"], flush=True)
    rt.reset()
    if rt.fw.state_digest() != init:
        raise RuntimeError("reset drift")
    files = {
        name: digest(ROOT / name)
        for name in (
            Path(__file__).name,
            "native_evidence_probe.py",
            "native_evidence.py",
            "native_confirm_cases.py",
            "native_plastic.py",
        )
    }
    write_report(
        path,
        dict(
            weights=info,
            sources=files,
            overlaps=overlap,
            count=len(material),
            cases=data,
            writes=receipts,
            results=evaluations,
            controls=test,
            reset_verified=True,
            seconds=round(monotonic() - t, 2),
        ),
    )
    print("complete", path.name, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--name", default="confirmation9")
    run(**vars(cli.parse_args()))
