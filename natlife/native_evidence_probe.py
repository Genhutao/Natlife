"""Compare generated answers, work performed and evidence in isolation.

The success metric for a value remains free, exact generation after a
counterfactual substitution. For missing observations we report actual
unmodified strings. An 'inactive' read alone is never a correct answer.
"""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

import psutil
import torch

from .native_alignment_probe import inputs as transfer
from .native_alignment_probe import missing, negatives, paired
from .native_balance_cases import inputs as temporal
from .native_balance_cases import trials, unreal
from .native_evidence import NAME, load
from .native_evidence_cases import controls, inputs, others
from .native_evidence_cases import paired as fresh_pairs
from .native_plastic import Plastic
from .native_plastic_probe import checksums, cold_test, historical, save_cold, schedule
from .native_trace_fit import REPORT, ROOT, STORE, digest, fingerprint, write_report
from .native_trace_probe import ablations, histories, summary
from .spoken_holdout import negatives as original
from .twin_probe import strict


def inert(rt, examples):
    bad = Counter()
    rows = []
    rt.reset()
    for category, event in examples:
        prior = rt.snapshot()
        record = rt.write(event)
        changed = any(not torch.equal(prior[k], v) for k, v in rt.snapshot().items())
        rows.append(dict(category=category, text=event, write=record, changed=changed))
        bad[category] += int(changed)
        rt.restore(prior)
    return dict(total=len(rows), errors=dict(bad), changed=sum(bad.values()), rows=rows)


def counterfactual(rt, part):
    # A different answer to an identical question must require different weights.
    rt.reset()
    cases = list(fresh_pairs())
    receipts = [rt.write(x[part]) for x in cases]
    snap = rt.snapshot()
    rt.reset()
    rt.restore(snap)
    rows = []
    for x, w in zip(cases, receipts, strict=True):
        q = x[3]
        value = x[part - 1]
        reply = rt.generate(q)
        rows.append(
            dict(
                event=x[part],
                write=w,
                question=q,
                reply=reply,
                value=value,
                correct=strict(reply["text"]) == value,
            )
        )
    return rows


def inventory(rows):
    return dict(
        n=len(rows),
        grounded=sum(row["grounded"] for row in rows),
        active=sum(row["active"] for row in rows),
        decisions=dict(Counter(row["action"] for row in rows)),
        answers=dict(Counter(row["text"] for row in rows)),
    )


def challenge(rt):
    a, b = [counterfactual(rt, part) for part in (2, 5)]
    same = sum(p["correct"] and q["correct"] for p, q in zip(a, b, strict=True))
    data = dict(both=same, first=a, second=b)
    tests = {}
    for status in ("empty", "near", "forgotten", "retained"):
        rt.reset()
        if status != "empty":
            for i in range(4 if status == "retained" else 1):
                if i:
                    rt.advance(1)
                for row in fresh_pairs():
                    rt.write(row[2])
        if status in ("forgotten", "retained"):
            rt.advance(24)
        before = rt.snapshot()
        queries = [row[6 if status == "near" else 3] for row in fresh_pairs()]
        results = [rt.generate(q) for q in queries]
        row = dict(queries=queries, summary=inventory(results), replies=results)
        if status == "retained":
            row.update(
                correct=sum(
                    strict(v["text"]) == x[1] for x, v in zip(fresh_pairs(), results, strict=True)
                )
            )
        else:
            # Same W1 and W2. No bypass, no new decoding parameters.
            row.update(no_extra=[rt.generate(q, enabled=False)["text"] for q in queries])
        if any(not torch.equal(before[k], v) for k, v in rt.snapshot().items()):
            raise RuntimeError("evaluation wrote experience")
        tests[status] = row
        print("fresh", status, row["summary"], flush=True)
    data.update(tests)
    return data


def other(rt):
    rt.reset()
    for row in fresh_pairs():
        rt.write(row[2])
    rows = []
    for q in others():
        record = rt.read(q)
        rows.append(
            dict(
                question=q,
                action=record.action,
                active=record.active,
                grounded=record.evidence,
                field=record.field,
            )
        )
    return dict(
        total=len(rows),
        triggered=sum(r["active"] for r in rows),
        actions=dict(Counter(r["action"] for r in rows)),
        rows=rows,
    )


@torch.no_grad()
def run(name=NAME, cold=False):
    if name != NAME and not name.isalnum():
        raise ValueError("name")
    path = STORE / (name + "_cold.pt")
    out = REPORT / (name + "_evaluation.json")
    if out.exists() or cold and (path.exists() or path.with_suffix(".spaced.pt").exists()):
        raise FileExistsError(out)
    t = monotonic()
    rt, info, ledger = load(name)
    protected = {
        k: {fingerprint(t) for t in source()}
        for k, source in (("fresh", inputs), ("temporal", temporal), ("transfer", transfer))
    }
    overlaps = {source: {k: len(v & h) for k, h in protected.items()} for source, v in ledger.items()}
    print("overlap", overlaps, flush=True)
    if any(n for v in overlaps.values() for n in v.values()):
        raise ValueError("protected input in training")
    if cold:
        save_cold(rt, path)
        return
    base = rt.fw.state_digest()
    group = list(trials())[:12]
    restarted = cold_test(rt, path, group)
    print("cold", [(k, v["scores"]["correct"]) for k, v in restarted.items()], flush=True)
    old = negatives(rt)
    recent = inert(rt, unreal())
    new = inert(rt, controls())
    first = inert(rt, (("prior", x) for x in original()))
    chat = other(rt)
    print(
        "writes",
        old["errors"],
        recent["errors"],
        new["errors"],
        first["errors"],
        "other",
        chat["actions"],
        flush=True,
    )
    fresh = challenge(rt)
    plain = Plastic(rt.fw, rt.net)
    rates = {}
    for tag, reader in (("original", plain), ("trained", rt)):
        rows = [counterfactual(reader, j) for j in (2, 5)]
        rates[tag] = sum(a["correct"] and b["correct"] for a, b in zip(*rows, strict=True))
    print("fresh pairs", rates, flush=True)
    near = missing(rt)
    variants = [row["reply"] for group_row in near["rows"] for row in group_row["absent"]]
    near.update(unsupported=inventory(variants))
    print("near", near["scores"]["correct"], near["unsupported"], flush=True)
    schedule(rt, group, [0])
    qs = [x[8] for x in group]
    absent = [rt.generate(q) for q in qs]
    informal = [rt.generate(x[7]) for x in group]
    temporal_miss = dict(
        queries=qs,
        summary=inventory(absent),
        rows=absent,
        alternate=informal,
        correct=sum(strict(r["text"]) == x[1] for r, x in zip(informal, group, strict=True)),
    )
    print("time", temporal_miss["correct"], temporal_miss["summary"], flush=True)
    additional = paired(rt)
    print("transfer", additional["scores"], flush=True)
    groups = historical(rt, ledger)
    scores = {k: summary(v) for k, v in groups.items()}
    print("paired", [(k, v["both"]) for k, v in scores.items()], flush=True)
    ablate = ablations(rt, groups["related"][:6] + groups["new"][:6])
    history = histories(rt, ledger)
    rt.reset()
    if rt.fw.state_digest() != base:
        raise RuntimeError("failed reset")
    files = checksums()
    files.update(
        {
            n: digest(ROOT / n)
            for n in [
                Path(__file__).name,
                "native_evidence.py",
                "native_evidence_cases.py",
                "native_balance_cases.py",
            ]
        }
    )
    mem = psutil.Process().memory_info()
    result = dict(
        weights=info,
        sources=files,
        overlaps=overlaps,
        counts={k: len(v) for k, v in protected.items()},
        scope="Development data; active denotes an injected residual, grounded indicates selected evidence. Review actual language.",
        cold=restarted,
        negatives=old,
        temporal_controls=recent,
        fresh_controls=new,
        prior_controls=first,
        unrelated=chat,
        fresh=fresh,
        same_input=rates,
        neighbours=near,
        temporal=temporal_miss,
        transfer=additional,
        scores=scores,
        groups=groups,
        history=history,
        ablations=ablate,
        reset_verified=True,
        resources=dict(
            seconds=round(monotonic() - t, 2),
            threads=torch.get_num_threads(),
            peak_bytes=getattr(mem, "peak_wset", mem.rss),
        ),
    )
    write_report(out, result)
    print("complete", out.name, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--name", default=NAME)
    cli.add_argument("--cold", action="store_true")
    run(**vars(cli.parse_args()))
