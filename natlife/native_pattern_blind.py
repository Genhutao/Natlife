"""Seal outputs before comparing independently authored episode pairs.

Both versions receive each utterance separately; history is discarded after
the fast-weight write. The blind set may only be called blind on first use.
"""

import argparse
import json
from collections import defaultdict

import torch

from .native_pattern_runtime import Pattern, load
from .native_trace_fit import REPORT, ROOT, STORE, digest, fingerprint, write_report
from .pattern_blind import cases
from .twin_probe import strict
from .visit_course import UNCERTAIN


def materials():
    files = (
        "native_pattern_blind.py",
        "pattern_blind.py",
        "native_pattern_runtime.py",
        "native_pattern.py",
        "native_trace_runtime.py",
        "native_phase.py",
        "native_plastic.py",
        "native_trace.py",
        "twin_probe.py",
        "visit_course.py",
    )
    return {s: digest(ROOT / s) for s in files}


def paths(tag):
    if not tag.isalnum():
        raise ValueError("bad tag")
    return STORE / f"pattern_blind_{tag}.json", REPORT / f"pattern_blind_{tag}.json"


@torch.no_grad()
def seal(tag, name, reader, gate, threads):
    local, final = paths(tag)
    if local.exists() or final.exists():
        raise FileExistsError(tag)
    source = materials()
    prompts = [(tuple(r["events"]), r["question"]) for r in cases()]
    rt, info, ledger = load(name, reader, gate, threads)
    inputs = {fingerprint(s) for evs, q in prompts for s in (*evs, q)}
    overlap = len(inputs & ledger)
    print("inputs", len(inputs), "overlap", overlap, flush=True)
    result = []
    for i, (events, q) in enumerate(prompts):
        rt.reset()
        blank = rt.generate(q)
        rt.reset()
        changes = [rt.write(s) for s in events]
        snapshot = rt.snapshot()
        rt.reset()
        fresh = Pattern(rt.fw, rt.net, rt.gate)
        fresh.restore(snapshot)
        answer = fresh.generate(q)
        fresh.reset()
        result.append(dict(answer=answer, blank=blank, updates=changes))
        if (i + 1) % 10 == 0:
            print(i + 1, len(prompts), flush=True)
    if source != materials() or len(result) != len(prompts):
        raise ValueError("materials changed")
    write_report(
        local,
        dict(
            name=name,
            reader=reader,
            gate=gate,
            weights=info,
            sources=source,
            inputs=len(inputs),
            reader_intersection=overlap,
            outputs=result,
        ),
    )
    print("sealed", tag, digest(local), flush=True)


def measure(pairs):
    rows = [v for pair in pairs for v in pair]
    count = len(rows)
    positive = sum(v["known"] for v in rows)
    return dict(
        total=count,
        known=positive,
        missing=count - positive,
        correct=sum(v["ok"] for v in rows),
        known_correct=sum(v["known"] and v["ok"] for v in rows),
        unknown_correct=sum(not v["known"] and v["ok"] for v in rows),
        blank_correct=sum(v["prior"] for v in rows),
        exact=sum(v["exact"] for v in rows),
        active=sum(v["active"] for v in rows),
        abstained=sum(v["empty"] for v in rows),
        pairs=len(pairs),
        both=sum(a["ok"] and b["ok"] for a, b in pairs),
        changed=sum(a["output"] != b["output"] for a, b in pairs),
    )


def score(data):
    paired = defaultdict(list)
    for row, prediction in zip(cases(), data["outputs"], strict=True):
        paired[row["pair"]].append((row, prediction))
    groups = defaultdict(list)
    for pair in paired.values():
        (left, _), (right, _) = pair
        for k in ("question", "mode", "topic"):
            if left[k] != right[k]:
                raise ValueError("incomparable pair")
        if left["events"][-1] != right["events"][-1] or left["expected"] == right["expected"]:
            raise ValueError("unmatched control")
        evaluated = []
        for r, pred in pair:
            answer = pred["answer"]
            given = answer["text"]
            gold = UNCERTAIN if r["expected"] is None else r["expected"]
            evaluated.append(
                dict(
                    known=r["expected"] is not None,
                    output=strict(given),
                    empty=strict(given) == strict(UNCERTAIN),
                    ok=strict(given) == strict(gold),
                    exact=given == gold,
                    active=bool(answer["active"]),
                    prior=strict(pred["blank"]["text"]) == strict(gold),
                )
            )
        for key in ("all", left["mode"], left["topic"]):
            groups[key].append(evaluated)
    return {k: measure(v) for k, v in groups.items()}


def compare(tags):
    sources = materials()
    if len(set(tags)) != len(tags) or not tags:
        raise ValueError("distinct versions required")
    sealed = {}
    for tag in tags:
        local, _ = paths(tag)
        saved = json.loads(local.read_text("utf8"))
        if saved["sources"] != sources:
            raise ValueError("different materials")
        sealed[tag] = saved
    for tag, saved in sealed.items():
        local, target = paths(tag)
        metrics = score(saved)
        meta = {k: v for k, v in saved.items() if k != "outputs"}
        report = dict(
            **meta,
            details=digest(local),
            groups=metrics,
            scope="Independent paired synthetic narratives. Strict trims surrounding punctuation symmetrically. 'Missing' is an exact learned uncertainty response. All chronology is presented in event order; no ordering by timestamp. The neural fast-weight reader is opt-in. Report input overlap separately.",
        )
        if target.exists():
            if json.loads(target.read_text("utf8")) != report:
                raise ValueError("report mismatch")
        else:
            write_report(target, report)
        print(tag, metrics["all"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    actions = parser.add_subparsers(required=True, dest="op")
    gen = actions.add_parser("seal")
    for k in ("tag", "name", "reader", "gate"):
        gen.add_argument("--" + k, required=True)
    gen.add_argument("--threads", type=int, default=1)
    actions.add_parser("compare").add_argument("tags", nargs="+")
    args = vars(parser.parse_args())
    if args.pop("op") == "compare":
        compare(**args)
    else:
        seal(**args)
