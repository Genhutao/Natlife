"""Ablate the two trained components and the two persistent fast matrices.

The four configurations share one Adhara2. Every episode is reset and
reloaded from W1 and W2 alone. Diagnostic strings never enter the runtime.
"""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

import psutil
import torch

from .native_alignment_probe import CARDS, extra_negatives
from .native_balance_cases import unreal
from .native_evidence_cases import controls
from .native_evidence_probe import inert
from .native_metric_probe import check, collect, run_old
from .native_telling import load
from .native_telling_cases import PARAPHRASES, inputs, reports
from .native_telling_fit import NAME
from .native_trace import FIELDS, batch
from .native_trace_fit import REPORT, ROOT, digest, fingerprint, write_report
from .spoken_holdout import negatives
from .twin_probe import strict


def episode_inputs(cards):
    for _, pattern, q, a, b in cards:
        yield from (pattern.format(a), pattern.format(b), q)


def overlap(ledger, texts):
    seen = {fingerprint(t) for t in texts}
    counts = {k: len(v & seen) for k, v in ledger.items()}
    if any(counts.values()):
        raise ValueError("training overlap", counts)
    return dict(distinct=len(seen), counts=counts)


def frames(rt, texts):
    pred = rt.net(batch(rt.fw.tokenizer, texts))
    for text, field, pair in zip(
        texts, pred.field.argmax(-1), pred.spans.argmax(-1), strict=True
    ):

        def span(a, b):
            return text[int(a) - 1 : int(b)] if a > 0 and b >= a else ""

        yield [
            (FIELDS[int(k)], *[span(a, b) for a, b in parts])
            for k, parts in zip(field, pair, strict=True)
            if k
        ]


def paired(rt, cards, generate=True):
    rows = []
    tally = Counter()
    for group, pattern, q, a, b in cards:
        replies = []
        events = [pattern.format(value) for value in (a, b)]
        for event, value in zip(events, (a, b), strict=True):
            rt.reset()
            stamp = rt.write(event)
            snap = rt.snapshot()
            rt.reset()
            rt.restore(snap)
            if generate:
                raw = rt.generate(q)
                answer = {
                    k: raw[k]
                    for k in (
                        "text",
                        "field",
                        "grounded",
                        "action",
                        "signal",
                        "strength",
                        "stop",
                    )
                }
                answer["exact"] = strict(answer["text"]) == value
                answer["correct"] = answer["grounded"] and answer["exact"]
            else:
                rr = rt.read(q)
                answer = dict(
                    grounded=rr.evidence,
                    field=rr.field,
                    signal=round(rr.signal, 5),
                    action=rr.action,
                )
            if any(not torch.equal(snap[k], x) for k, x in rt.snapshot().items()):
                raise ValueError("changed record after read")
            answer.update(
                written=bool(stamp["fields"]),
                status=stamp["status"],
                fields=stamp["fields"],
            )
            replies.append(answer)
        tally.update(
            pairs=1,
            outputs=2,
            written=sum(r["written"] for r in replies),
            grounded=sum(r["grounded"] for r in replies),
            both_grounded=int(all(r["grounded"] for r in replies)),
        )
        if generate:
            tally.update(
                exact=sum(r["exact"] for r in replies),
                supported=sum(r["correct"] for r in replies),
                both=int(all(r["correct"] for r in replies)),
                false=sum(r["grounded"] and not r["exact"] for r in replies),
            )
            rows.append(
                dict(
                    group=group,
                    question=q,
                    events=events,
                    targets=(a, b),
                    answers=replies,
                    frames=list(frames(rt, [*events, q])),
                )
            )
    return dict(totals=dict(tally), rows=rows)


def cross(rt):
    material = list(reports())
    results = {}
    question = lambda key, value: [
        (r[key], r[value] if value else None) for r in material
    ]

    def inspect(label, key="direct", target="expected"):
        result = check(rt, question(key, target))
        results[label] = result
        print(
            label,
            {k: v for k, v in result["stats"].items() if isinstance(v, int) and v},
            flush=True,
        )

    def history(spaced):
        rt.reset()
        records = []
        for i in range(4):
            if i and spaced:
                rt.advance(1)
            records.append(collect(rt, [r["day" + str(i + 1)] for r in material]))
            if i == 0 and spaced:
                inspect("day1")
                inspect("rephrased", "indirect")
                inspect("other_place", "changed_place", None)
                inspect("other_subject", "changed_subject", None)
        rt.advance(24)
        snapshot = rt.snapshot()
        rt.reset()
        rt.restore(snapshot)
        return records, snapshot

    same, _ = history(False)
    inspect("one_day_24")
    spaced, snap = history(True)
    inspect("four_days_24")
    inspect("indirect_24", "indirect")
    receipt = collect(rt, [x["withdraw"] for x in material])
    changed = any(not torch.equal(snap[k], v) for k, v in rt.snapshot().items())
    inspect("after_distractors")
    rt.restore(snap)
    revisions = collect(rt, [x["fix"] for x in material])
    inspect("correction", "direct", "corrected")
    rt.advance(24)
    # One genuine correction should overwrite old consolidation without
    # carrying its strength. No new rehearsal occurs for 24 additional days.
    inspect("after_correction_24", "direct", None)
    for key in ("live_W1", "live_W2"):
        rt.restore(snap)
        getattr(rt.memory, key).copy_(getattr(rt.memory, key[5:] + "_init"))
        inspect("removed_" + key)
    rt.restore(snap)
    rt.advance(360)
    inspect("long_gap", "direct", None)
    return dict(
        same=same,
        spaced=spaced,
        unsupported=receipt,
        unsupported_changed=changed,
        corrections=revisions,
        results=results,
    )


def controls_report(rt):
    checks = {}
    for name, rows in (
        ("spoken", (("legacy", n) for n in negatives())),
        ("alignment", extra_negatives()),
        ("temporal", unreal()),
        ("withdrawals", controls()),
    ):
        records = inert(rt, rows)
        checks[name] = dict(
            total=records["total"],
            changed=records["changed"],
            failures=[row for row in records["rows"] if row["changed"]],
        )
    return checks


def sources():
    return {
        n: digest(ROOT / n)
        for n in (
            Path(__file__).name,
            "native_telling.py",
            "native_telling_cases.py",
            "native_metric.py",
            "native_metric_pointer.py",
            "native_metric_probe.py",
            "native_plastic.py",
            "native_trace_runtime.py",
            "native_revisit.py",
            "native_evidence.py",
            "native_alignment_probe.py",
            "native_balance_cases.py",
            "native_evidence_cases.py",
            "native_evidence_probe.py",
            "native_revisit_probe.py",
            "twin_probe.py",
            "spoken_holdout.py",
        )
    }


def comparisons(arms, ledger, cards, full=False):
    out = {"overlaps": overlap(ledger, episode_inputs(cards))}
    for name, model in arms.items():
        data = paired(model, cards, generate=full or name in ("baseline", "both"))
        out[name] = data
        print(name, data["totals"], flush=True)
    return out


@torch.no_grad()
def run(tag=NAME, regression=False, blind=False):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    start = monotonic()
    if not tag.replace("_", "").isalnum() or (regression and blind):
        raise ValueError("options")
    dest = REPORT / (
        tag + ("_legacy" if regression else "_blind" if blind else "_probe") + ".json"
    )
    if dest.exists():
        raise FileExistsError(dest)
    src = sources()
    arms, info, ledger = load(tag)
    handle = arms["baseline"]
    before = handle.fw.state_digest()
    data = {}
    if regression:
        data["legacy"] = run_old(arms["both"], ledger)
    elif blind:
        from .native_telling_external import UNSEEN

        src["native_telling_external.py"] = digest(ROOT / "native_telling_external.py")
        data["external"] = comparisons(arms, ledger, UNSEEN, full=True)
    else:
        data["held"] = overlap(ledger, inputs())
        data["development"] = comparisons(arms, ledger, CARDS)
        data["new"] = comparisons(arms, ledger, PARAPHRASES)
        for name in ("baseline", "both"):
            print(name, flush=True)
            data[name] = dict(
                cross=cross(arms[name]), controls=controls_report(arms[name])
            )
    handle.reset()
    if before != handle.fw.state_digest():
        raise ValueError("reset")
    resources = dict(
        seconds=round(monotonic() - start, 2),
        threads=torch.get_num_threads(),
        peak_bytes=psutil.Process().memory_info().peak_wset,
    )
    print(resources, flush=True)
    write_report(
        dest,
        dict(
            weights=info,
            sources=src,
            resources=resources,
            reset_verified=True,
            scope="Both means two grounded and correct free generations for the same question under opposite facts. Empty ablation rows indicate only the decision was measured. Derived synthetic probes with simulated calendar steps, no deployment.",
            **data,
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--tag", default=NAME)
    cli.add_argument("--regression", action="store_true")
    cli.add_argument("--blind", action="store_true")
    run(**vars(cli.parse_args()))
