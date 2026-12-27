"""Cold reopen experiment for independent occurrences, collision and forgetting.

Run `write` and `read` in separate processes. The intermediate image is local,
weights-only, synthetic, and never contains expected strings, dialogue or prompts.
"""

import argparse
import os
from collections import Counter, defaultdict
from dataclasses import replace
from time import monotonic

import torch

from .continual import digest
from .occasion_bank import Focus
from .occasion_link import load as load_base
from .occasion_state import dump, load
from .trace_context import TraceBank
from .trace_context_audit import ROOT, freeze, output, save
from .trace_context_cases import CHRONOLOGY, MODES, RUNS, repeat
from .trace_context_dialogue import resolve
from .trace_context_eval import admit
from .trace_context_report import overlap, report


def sources(reader_name):
    return report(reader_name, "trace_context_lifecycle", "trace_context_eval")


def artifacts(tag):
    if not tag.isalnum():
        raise ValueError("invalid run")
    folder = ROOT / "adapters"
    return folder / f"trace_context_{tag}.pt", folder / f"trace_context_{tag}.log.json"


def models(reader_name):
    base = load_base(capacity=72, verify=True)
    return {"base": base, "joint": TraceBank.from_bank(base, reader=reader_name)}


def keys(split):
    for n in range(RUNS[split]):
        for mode in MODES:
            for swap in (0, 1):
                for arm in ("structured", "spoken"):
                    for version in ("base", "joint"):
                        yield n, mode, swap, arm, version


def writer(split, tag, reader_name):
    profile, stamp = artifacts(tag)
    if stamp.exists() or profile.exists():
        raise FileExistsError(tag)
    frozen = freeze(split)
    before = sources(reader_name)
    nets = models(reader_name)
    images = {}
    progress = defaultdict(Counter)
    for key in keys(split):
        run, mode, swap, arm, version = key
        net = nets[version]
        seq = repeat(split, run, mode, swap)
        state = None
        counts = progress[arm + "_" + version]
        for obs in seq.history:
            state, event = admit(net, state, obs, arm)
            counts["turns"] += 1
            counts["admitted"] += int(bool(event and event.status == obs.control.action))
            if event and event.status == "record":
                expected = net.unpack(obs.control, obs.day, state.turn, True)
                counts["records"] += 1
                counts["full_record"] += state.rows[-1].values() == frozenset(
                    k.address for k in expected.values()
                )
        images[key] = dump(net, state)
    if before != sources(reader_name):
        raise ValueError("changed dependencies")
    with profile.open("xb") as f:
        torch.save(images, f)
    save(
        stamp,
        {
            "count": len(images),
            "reader": reader_name,
            "overlap": overlap(reader_name),
            "bytes": profile.stat().st_size,
            "sha256": digest(profile),
            "provenance": before,
            "frozen": frozen,
            "pid": os.getpid(),
            "writes": progress,
        },
    )
    print("wrote", len(images), "synthetic numeric snapshots", progress, flush=True)


def intervention(state, other, variant):
    if variant == "normal":
        return state
    if variant == "only_fast":
        return replace(state, habits=())
    if variant == "only_slow":
        return replace(state, rows=(), postings=None)
    if variant == "blank":
        return replace(state, rows=(), postings=None, habits=())
    if variant == "zero_slow":
        # Keep witness ids and every condition. Remove only slow directions.
        empty = tuple(replace(h, direction=torch.zeros_like(h.direction)) for h in state.habits)
        return replace(state, habits=empty, rows=(), postings=None)
    if variant == "swap_slow":

        def identity(x):
            return x.field, tuple((w.day, w.turn) for w in x.support)

        twins = {identity(p): p.direction for p in other.habits if p.field == "food"}
        replaced = tuple(
            replace(p, direction=twins[identity(p)]) if identity(p) in twins else p
            for p in state.habits
        )
        return replace(state, habits=replaced)
    if variant == "swap_fast":
        cells = {e.turn: e.get("food") for e in other.rows}

        def swap(e):
            c = cells.get(e.turn)
            if not c:
                return e
            return replace(
                e,
                cells=tuple(
                    replace(x, factors=c.factors, concept=c.concept) if x.field == "food" else x
                    for x in e.cells
                ),
            )

        return replace(state, rows=tuple(swap(e) for e in state.rows), postings=None)
    raise ValueError(variant)


def read_model(net, state, seq, arm, habit, age):
    when = seq.day + age
    turn = state.turn + 1
    if arm == "spoken":
        time = ("今天", "昨天")[age] if age < 2 else f"{age}天前"
        text = seq.query if habit else seq.recollection.replace("今天", time)
        ns, out = resolve(net, state, text, when, turn)
    else:
        ns = net.advance(state, when, turn)
        conditions = (net.cell("person", seq.who, turn),)
        if not habit:
            conditions += (net.cell("day", str(seq.day), turn),)
        focus = Focus("food", conditions, turn, when, habit)
        ns, out = net.answer(ns, focus)
    good_kind = bool(ns.focus and ns.focus.target == "food" and ns.focus.habit == habit)
    if good_kind:
        expected = {net.cell("person", seq.who, turn).address}
        if not habit:
            expected.add(net.cell("day", str(seq.day), turn).address)
        good_kind = expected == {x.address for x in ns.focus.anchors}
    return ns, out, good_kind


def expected(seq, mode, variant, habit):
    if variant == "blank":
        return "", ()
    if habit:
        if mode not in ("spaced", "collision") or variant in ("only_fast", "zero_slow"):
            return "", ()
        return (seq.other if variant == "swap_slow" else seq.food), seq.supports
    if mode == "retold" or variant in ("only_slow", "zero_slow"):
        return "", ()
    if mode == "amended":
        return (seq.food if variant == "swap_fast" else seq.other), (3, 4)
    refs = seq.supports if mode == "same" else (seq.supports[-1],)
    return (seq.other if variant == "swap_fast" else seq.food), refs


def scenarios(mode):
    for habit in (False, True):
        yield "normal", habit, 0
    if mode in ("spaced", "collision"):
        for v in (
            "only_fast",
            "only_slow",
            "swap_fast",
            "swap_slow",
            "blank",
            "zero_slow",
        ):
            for habit in (False, True):
                yield v, habit, 0
        yield "only_slow", True, 24
    if mode in ("single", "spaced", "collision", "amended"):
        for age in CHRONOLOGY[1:]:
            yield "normal", True, age
            if age <= 31:
                yield "normal", False, age


def reader(split, tag, reader_name):
    import json

    result = output(tag)
    profile, stamp = artifacts(tag)
    meta = json.loads(stamp.read_text(encoding="utf8"))
    if (
        meta["pid"] == os.getpid()
        or meta["sha256"] != digest(profile)
        or meta["frozen"] != json.loads(json.dumps(freeze(split)))
        or meta["provenance"] != sources(reader_name)
    ):
        raise ValueError("requires a different process, an intact profile and frozen sources")
    archive = torch.load(profile, map_location="cpu", weights_only=True)
    if set(archive) != set(keys(split)):
        raise ValueError("missing profile arm")
    nets = models(reader_name)
    results = defaultdict(Counter)
    failures = {}
    examples = {}
    for key in keys(split):
        run, mode, swap, arm, version = key
        seq = repeat(split, run, mode, swap)
        net = nets[version]
        state = load(net, archive[key], seq.day, len(seq.history))
        other = load(net, archive[(run, mode, 1 - swap, arm, version)], seq.day, len(seq.history))
        if state.previous or state.focus or state.pending:
            raise ValueError("loaded a short-lived prompt")
        for variant, habit, age in scenarios(mode):
            trial = intervention(state, other, variant)
            viewed, out, exact = read_model(net, trial, seq, arm, habit, age)
            goal, refs = expected(seq, mode, variant, habit)
            delivered = bool(out and out.status == "answer")
            match = bool(delivered and exact and goal and (out.value, out.sources) == (goal, refs))
            absent = bool(out and not delivered and out.status == "missing" and not out.sources)
            level = "habit" if habit else "dated"
            group = arm, version, mode, variant, level, age
            stats = results[group]
            stats.update(
                n=1,
                exact_query=int(exact),
                can_answer=int(bool(goal)),
                correct_read=int(match),
                wrong_read=int(delivered and not match),
                missing=int(absent),
                strict_empty=int(not goal and exact and absent),
                skip=int(out is None),
                question_write=int(bool(out and out.status in ("record", "append", "amend"))),
                remaining_fast=len(viewed.rows),
                remaining_slow=len(viewed.habits),
            )
            # A distant date is a retention curve, not a new correctness target.
            if (age == 0 or variant == "only_slow") and not (match if goal else exact and absent):
                ident = (arm, version, mode, level, variant)
                if ident not in failures:
                    failures[ident] = {
                        "key": key,
                        "probe": group,
                        "query": seq.query if habit else seq.recollection,
                        "expected": [goal, refs],
                        "actual": [out.status, out.value, out.sources] if out else None,
                        "exact_query": exact,
                    }
            if mode == "collision" and variant == "only_slow" and age == 24 and match:
                examples.setdefault(
                    (arm, version),
                    {
                        "key": key,
                        "question": seq.query,
                        "value": out.value,
                        "sources": out.sources,
                        "trace": out.trace,
                        "variable_parameters": trial.count(),
                        "day": seq.day + age,
                    },
                )
    if meta["provenance"] != sources(reader_name):
        raise ValueError("evaluation changed before completion")
    names = ("arm", "model", "condition", "ablation", "request", "days_after")
    data = [dict(zip(names, k, strict=True), **v) for k, v in sorted(results.items())]
    save(
        result,
        {
            "creation": meta,
            "reopened_in_new_process": True,
            "examples": list(examples.values()),
            "failures": list(failures.values()),
            "groups": data,
            "scope": (
                "Structured or natural-language admissions and questions from the indicated split. Synthetic dates. "
                "The dated question refers to the last recording date even after time advances. Each age is forked "
                "from an unchanged cold profile. A hit requires correct query semantics, payload and full provenance. "
                "An absent claim must explicitly return missing for full credit. Wrong reads include partial provenance. "
                "Long delays measure recall, not indefinite retention. A swap changes only corresponding food tensors, "
                "leaving source metadata and the other memory speed unchanged. No user profiles or shared weights written."
            ),
        },
    )
    for row in data:
        if row["condition"] == "collision" and row["request"] == "habit" and row["days_after"] == 0:
            print(
                " ".join(
                    str(row[k])
                    for k in (
                        "arm",
                        "model",
                        "ablation",
                        "n",
                        "correct_read",
                        "strict_empty",
                        "wrong_read",
                    )
                )
            )


@torch.inference_mode()
def run(action, split, tag, reader_name):
    start = monotonic()
    (writer if action == "write" else reader)(split, tag, reader_name)
    print("elapsed", round(monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("write", "read"))
    parser.add_argument("split", choices=("dev", "test"))
    parser.add_argument("tag")
    parser.add_argument("--reader-name")
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
