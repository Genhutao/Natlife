"""Cold, free-generation evaluations of the competitive native-weight path.

All experiments are synthetic. Run --cold in a separate process first.
A low association signal is never scored as an honest natural-language
answer. The raw model's output is retained on a miss too.
"""

import argparse
import json
import time
from collections import Counter
from hashlib import sha256
from pathlib import Path

import psutil
import torch

from .native_alignment_probe import capacity, missing, negatives, paired, seal
from .native_alignment_probe import inputs as previous_inputs
from .native_balance_cases import inputs as temporal_inputs
from .native_balance_cases import trials, unreal
from .native_plastic import CHANNELS, FLOOR, HALF_LIVES, MARGIN, UNITS, load
from .native_trace_fit import REPORT, ROOT, STORE, digest, fingerprint, write_report
from .native_trace_probe import ablations, challenge, histories, pairs, prepare, summary
from .native_trace_runtime import GAIN
from .spoken_holdout import negatives as prior_negatives
from .twin_probe import strict


def checksums():
    files = [
        Path(__file__).name,
        "native_plastic.py",
        "native_trace.py",
        "native_trace_runtime.py",
        "native_phase.py",
        "native_trace_probe.py",
        "native_alignment_probe.py",
        "native_balance_cases.py",
    ]
    return {n: digest(ROOT / n) for n in files}


def answer(rt, q, t):
    reading = rt.read(q)
    row = rt.generate(q)
    row.update(
        correct=strict(row["text"]) == t,
        strength=round(reading.strength, 6),
        consolidation=round(reading.consolidation, 6),
    )
    return row


def historical(rt, ledger):
    groups = {"related": [], "new": [], "spoken": []}
    for group, i, category, q, events, targets in pairs():
        writes, weights = [], []
        for e in events:
            rt.reset()
            writes.append(rt.write(e))
            weights.append(rt.snapshot())
        replies = []
        for s in weights:
            rt.restore(s)
            replies.append(rt.generate(q))
        groups[group].append(
            dict(
                category=category,
                events=events,
                question=q,
                targets=targets,
                writes=writes,
                replies=replies,
                event_overlap=sum(fingerprint(e) in ledger["event"] for e in events),
                question_overlap=int(fingerprint(q) in ledger["query"]),
            )
        )
    return groups


def total(answers):
    return dict(
        count=len(answers),
        correct=sum(row["correct"] for row in answers),
        active=sum(row["active"] for row in answers),
        nonempty=sum(bool(row["text"].strip()) for row in answers),
        strength=[round(row["strength"], 4) for row in answers],
        consolidation=[round(row["consolidation"], 4) for row in answers],
    )


def schedule(rt, group, spacing):
    # Match the counts for the same-day and spaced conditions. Inputs
    # alternate in wording. Exposure at day zero means the latest writing.
    rt.reset()
    counts = Counter()
    for i, elapsed in enumerate(spacing):
        rt.advance(elapsed)
        for row in group:
            receipt = rt.write(row[3 + i % 2])
            counts["events"] += 1
            for u in receipt["writes"]:
                counts["accepted"] += 1
                counts["same"] += int(u["reused"])
                counts["conflict"] += int(u["conflict"])
    return dict(counts)


def snapshot_test(rt, group, spacing):
    receipts = schedule(rt, group, spacing)
    state = rt.snapshot()
    days = {}
    for day in (0, 1, 7, 24, 180):
        rt.restore(state)
        rt.advance(day)
        before = rt.snapshot()
        rows = [answer(rt, q, a) for x, a, b, w, r, c, q, other, n in group]
        if not all(torch.equal(v, before[k]) for k, v in rt.snapshot().items()):
            raise ValueError("reading changed later recall")
        days[str(day)] = {"scores": total(rows), "rows": rows}
    return dict(schedule=spacing, writes=receipts, days=days)


def pressure(rt, group, rest, spacing):
    receipts = schedule(rt, group, spacing)
    rows = {}
    for i in range(len(rest) + 1):
        if i in (0, 96, 192, 248, 256, 276):
            sub = [answer(rt, q, a) for x, a, b, w, r, c, q, other, n in group]
            seen = [rt.read(q).active for x, a, b, w, r, c, q, alt, n in rest[:i]]
            absent = [rt.read(n).active for x, a, b, w, r, c, q, alt, n in group]
            m = rt.memory
            rows[str(i)] = dict(
                scores=total(sub),
                rows=sub,
                competing_active=sum(seen),
                near_active=sum(absent),
                occupied=int((rt.columns()[1] > 0).sum()),
                drift=[
                    round(float((getattr(m, f"live_{k}") - getattr(m, f"{k}_init")).norm()), 5)
                    for k in ("W1", "W2")
                ],
            )
        if i < len(rest):
            rt.write(rest[i][3])
    return dict(schedule=spacing, writes=receipts, levels=rows)


def overwrite(rt, group):
    schedule(rt, group, [0, 1, 1, 1])
    rt.advance(5)
    receipts = [rt.write(r[5]) for r in group]
    state = rt.snapshot()
    outcomes = {}
    for day in (0, 4, 5, 24):
        rt.restore(state)
        rt.advance(day)
        rows = [answer(rt, q, b) for x, a, b, w, r, c, q, other, n in group]
        old = sum(strict(v["text"]) == r[1] for r, v in zip(group, rows, strict=True))
        outcomes[str(day)] = {"scores": total(rows), "rows": rows, "old": old}
    return dict(writes=receipts, days=outcomes)


def unseen(rt, group):
    rt.reset()
    for row in group:
        rt.write(row[3])
    original = [answer(rt, q, a) for x, a, b, w, r, c, q, alt, n in group]
    alternate = [answer(rt, alt, a) for x, a, b, w, r, c, q, alt, n in group]
    absent = [rt.generate(n) for x, a, b, w, r, c, q, alt, n in group]
    nochange = []
    for label, text in unreal():
        before = rt.snapshot()
        reply = rt.write(text)
        changed = any(not torch.equal(before[k], v) for k, v in rt.snapshot().items())
        nochange.append(dict(text=text, family=label, changed=changed, receipt=reply))
        rt.restore(before)
    return dict(
        known=dict(scores=total(original), rows=original),
        alternate=dict(scores=total(alternate), rows=alternate),
        absent=dict(
            active=sum(row["active"] for row in absent),
            nonempty=sum(bool(row["text"].strip()) for row in absent),
            rows=absent,
        ),
        negative_writes=dict(
            total=len(nochange),
            changes=sum(row["changed"] for row in nochange),
            errors=dict(Counter(row["family"] for row in nochange if row["changed"])),
            rows=nochange,
        ),
    )


def save_cold(rt, path):
    prepare(rt, path)
    # Persist only the two matrices, even for the cross-day condition.
    schedule(rt, list(trials())[:12], [0, 1, 1, 1])
    with path.with_suffix(".spaced.pt").open("xb") as f:
        torch.save(rt.snapshot(), f)


def cold_test(rt, path, group):
    rows = {}
    for key, file, days, cases in [
        ("revised", path, 0, [(q, t[0]) for q, _, _, t in challenge()]),
        ("spaced", path.with_suffix(".spaced.pt"), 24, [(r[6], r[1]) for r in group]),
    ]:
        rt.restore(torch.load(file, weights_only=True, map_location="cpu"))
        rt.advance(days)
        replies = [answer(rt, q, t) for q, t in cases]
        rows[key] = dict(sha256=digest(file), days=days, scores=total(replies), rows=replies)
    return rows


@torch.no_grad()
def run(tag, cold=False):
    if not tag.isalnum():
        raise ValueError(tag)
    path = STORE / f"native_plastic_cold_{tag}.pt"
    out = REPORT / f"native_plastic_probe_{tag}.json"
    if out.exists() or (cold and (path.exists() or path.with_suffix(".spaced.pt").exists())):
        raise FileExistsError(out)
    start = time.perf_counter()
    rt, info, ledger = load(tag)
    previous = {fingerprint(t) for t in previous_inputs()}
    held = {fingerprint(t) for t in temporal_inputs()}
    overlaps = {
        key: dict(previous=len(v & previous), temporal=len(v & held)) for key, v in ledger.items()
    }
    print(tag, "overlaps", overlaps, flush=True)
    if any(n for v in overlaps.values() for n in v.values()):
        raise RuntimeError("held text reached training")
    if cold:
        save_cold(rt, path)
        return
    initial = rt.fw.state_digest()
    all_rows = list(trials())
    group = all_rows[:12]
    cold_rows = cold_test(rt, path, group)
    print("cold", [(k, v["scores"]["correct"]) for k, v in cold_rows.items()], flush=True)
    transfer = paired(rt)
    near = missing(rt)
    reject = negatives(rt)
    cap = capacity(rt)
    print("transfer", transfer["scores"], near["scores"], reject["errors"], flush=True)
    print(
        "capacity",
        [(r["n"], r["first"]["correct"], r["absent_active"]) for r in cap["levels"]],
        flush=True,
    )
    fresh = unseen(rt, group)
    print(
        "variant",
        fresh["known"]["scores"]["correct"],
        fresh["alternate"]["scores"]["correct"],
        fresh["absent"]["active"],
        fresh["negative_writes"]["errors"],
        flush=True,
    )
    plans = dict(one=[0], repeated=[0, 0, 0, 0], spaced=[0, 1, 1, 1])
    seasonal = {}
    for name, spacing in plans.items():
        seasonal[name] = snapshot_test(rt, group, spacing)
        print(
            name,
            [
                (d, row["scores"]["correct"], row["scores"]["active"])
                for d, row in seasonal[name]["days"].items()
            ],
            flush=True,
        )
    conflict = overwrite(rt, group)
    loads = {}
    for name in ("repeated", "spaced"):
        loads[name] = pressure(rt, group, all_rows[12:], plans[name])
        print(
            name,
            "pressure",
            [
                (d, row["scores"]["correct"], row["near_active"])
                for d, row in loads[name]["levels"].items()
            ],
            flush=True,
        )
    groups = historical(rt, ledger)
    scores = {k: summary(v) for k, v in groups.items()}
    print("old", [(k, v["both"]) for k, v in scores.items()], flush=True)
    ablate = ablations(rt, groups["related"][:6] + groups["new"][:6])
    history = histories(rt, ledger)
    negatives_prior = []
    for text in prior_negatives():
        rt.reset()
        if rt.write(text)["writes"]:
            negatives_prior.append(text)
    rt.reset()
    if rt.fw.state_digest() != initial:
        raise RuntimeError("reset failed")
    ps = psutil.Process().memory_info()
    report = dict(
        weights=info,
        sources=checksums(),
        previous_cases=seal(),
        overlaps=overlaps,
        temporal_hash=sha256(json.dumps(all_rows, ensure_ascii=False).encode()).hexdigest(),
        counts=dict(previous=len(previous), temporal=len(held)),
        units=UNITS,
        channels=CHANNELS,
        gain=GAIN,
        floor=FLOOR,
        margin=MARGIN,
        half_lives=HALF_LIVES,
        reset_verified=True,
        scores=scores,
        cold=cold_rows,
        transfer=transfer,
        neighbours=near,
        negatives=reject,
        capacity=cap,
        temporal_examples=group,
        unseen=fresh,
        elapsed=seasonal,
        conflict=conflict,
        pressure=loads,
        ablations=ablate,
        histories=history,
        negative_writes=negatives_prior,
        groups=groups,
        resources=dict(
            seconds=round(time.perf_counter() - start, 2),
            threads=torch.get_num_threads(),
            peak_bytes=getattr(ps, "peak_wset", ps.rss),
        ),
    )
    write_report(out, report)
    print("complete", out.name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--cold", action="store_true")
    run(**vars(parser.parse_args()))
