"""Paired free generation before and after a second read of the same weights."""

from pathlib import Path
from time import monotonic

import torch

from .native_alignment_probe import capacity_cases, neighbours
from .native_balance_cases import trials
from .native_evidence import Evidence
from .native_evidence_cases import paired
from .native_revisit import load
from .native_trace_fit import REPORT, ROOT, digest, write_report
from .native_visit_probe import old_material, visits
from .twin_probe import strict


def probes():
    prior = list(neighbours())
    yield (
        "similar",
        [x[0] for x in prior],
        [(x[2], x[1]) for x in prior] + [(q, None) for x in prior for q in x[3:]],
    )
    for key, rows in (("old", list(old_material())), ("new", list(visits()))):
        qs = (
            [(x["question"], x["location"]) for x in rows]
            + [(x["alternate"], x["location"]) for x in rows]
            + [(x["neighbour"], None) for x in rows]
        )
        yield key, [x["put"] for x in rows], qs
    time = list(trials())
    yield (
        "load",
        [x[3] for x in time[:192]],
        [(x[6], x[1]) for x in time[:12]] + [(x[8], None) for x in time[:12]],
    )
    items, unseen = capacity_cases()
    yield (
        "compounds",
        [x[0] for x in items],
        [(x[1], x[2]) for x in items[-8:]] + [(q, None) for q in unseen],
    )
    for i in (2, 5):
        yield (
            "replacement" + str(i),
            [x[i] for x in paired()],
            [(x[3], x[i - 1]) for x in paired()] + [(x[6], None) for x in paired()],
        )


def stats(items):
    return dict(
        n=len(items),
        answers=sum(r["expected"] is not None for r in items),
        absent=sum(r["expected"] is None for r in items),
        correct=sum(
            r["expected"] is not None and strict(r["reply"]["text"]) == r["expected"] for r in items
        ),
        false=sum(r["expected"] is None and r["reply"]["grounded"] for r in items),
        retry=sum(r["recovered"] for r in items),
        unsupported=[
            r["reply"]["text"] for r in items if r["expected"] is None and r["reply"]["grounded"]
        ],
    )


@torch.no_grad()
def run():
    path = REPORT / "native_revisit_v10.json"
    if path.exists():
        raise FileExistsError(path)
    rt, info, ledger = load()
    before = Evidence(rt.fw, rt.net, rt.status, rt.expression)
    initial = rt.fw.state_digest()
    start = monotonic()
    tests = {}
    exams = list(probes())
    exams.sort(key=lambda row: 0 if row[0].startswith("replacement") else 1)
    for group, events, queries in exams:
        rt.reset()
        for i in range(4 if group.startswith("replacement") else 1):
            if i:
                rt.advance(1)
            for t in events:
                rt.write(t)
        if group.startswith("replacement"):
            rt.advance(24)
        fixed = rt.snapshot()
        results = {}
        for key, reader in (("one", before), ("retry", rt)):
            rows = []
            for q, t in queries:
                baseline = before.read(q)
                answer = reader.generate(q)
                rows.append(
                    dict(
                        question=q,
                        expected=t,
                        reply=answer,
                        recovered=not baseline.evidence and answer["grounded"],
                    )
                )
            if any(not torch.equal(v, fixed[k]) for k, v in rt.snapshot().items()):
                raise RuntimeError("changed during recall")
            results[key] = dict(scores=stats(rows), rows=rows)
            print(group, key, results[key]["scores"], flush=True)
        tests[group] = dict(events=events, results=results)
    rt.reset()
    if rt.fw.state_digest() != initial:
        raise RuntimeError("reset")
    sources = {
        k: digest(ROOT / k)
        for k in (
            Path(__file__).name,
            "native_revisit.py",
            "native_visit_probe.py",
            "native_evidence.py",
            "native_plastic.py",
        )
    }
    write_report(
        path,
        dict(
            weights=info,
            tests=tests,
            sources=sources,
            reset_verified=True,
            seconds=round(monotonic() - start, 2),
        ),
    )
    print("complete", path.name, flush=True)


if __name__ == "__main__":
    run()
