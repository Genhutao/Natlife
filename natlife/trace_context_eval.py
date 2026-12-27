"""Compare utterance replay, persisted numeric memory and interventions.

A common frozen reader predicts all fields of each spoken observation. A
separate structured arm isolates memory from parsing. Neither runtime gets
a desired value, a topic id, future events or knowledge of the intervention.
"""

import argparse
import io
import math
from collections import Counter, defaultdict
from dataclasses import replace
from statistics import mean
from time import perf_counter

import torch

from .occasion_bank import Focus
from .occasion_hint import GROUPS
from .occasion_hint_index import direction
from .occasion_link import load as load_base
from .occasion_state import dump, load
from .trace_context import TraceBank, index, walk
from .trace_context_audit import freeze, output, save
from .trace_context_cases import SIZES, streams
from .trace_context_dialogue import resolve
from .trace_context_report import overlap
from .trace_context_report import report as proof


def admit(net, state, observation, arm):
    turn = state.turn + 1 if state is not None else 1
    if arm == "spoken":
        return resolve(net, state, observation.text, observation.day, turn)
    if arm == "structured":
        return net.step(state, None, observation.day, turn, parsed=observation.control)
    raise ValueError("invalid arm")


def archive(net, history, arm):
    state, ok = None, 0
    tokens = 0
    for item in history:
        state, out = admit(net, state, item, arm)
        tokens += len(net.basis.ids(item.text))
        if out and out.status == "record":
            expected = net.unpack(item.control, item.day, state.turn, True)
            ok += state.rows[-1].values() == frozenset(c.address for c in expected.values())
    return state, {
        "attempted": len(history),
        "full_writes": ok,
        "retained": len(state.rows),
        "input_tokens": tokens,
        "fast_and_slow": state.count(),
    }


def bind(net, evidence, turn):
    return tuple(
        direction(GROUPS.index(value), (turn,))
        if field.endswith("_family")
        else net.cell(field, value, turn)
        for field, value in evidence
    )


def parse(net, archive, day, q, arm):
    turn = archive.turn + 1
    if arm == "spoken":
        state, out = resolve(net, archive, q.text, day, turn)
        changed = bool(out and out.status in ("record", "append", "amend"))
        return state, state.focus if not changed else None, changed
    state = net.advance(archive, day, turn)
    return state, Focus(q.target, bind(net, q.evidence, turn), turn, day), False


def correct_cues(net, focus, q):
    if not focus or focus.target != q.target or focus.habit:
        return False
    return {c.address for c in focus.anchors} == {
        c.address for c in bind(net, q.evidence, focus.turn)
    }


def grade(out, q, valid):
    if not valid or not out or out.status != q.status or out.field != q.target:
        return False
    if q.status != "answer":
        return not out.sources and not out.value
    if (out.value, out.sources) != (q.value, q.sources):
        return False
    expected = {k: q.sources for k, _ in q.evidence}
    expected[q.target] = q.sources
    return dict(out.trace) == expected


def perturb(state, focus, first):
    """Drop the newest id from one nonempty posting. The labels are not inspected."""
    if not first:
        return state, False
    key = next((a.address for a in focus.anchors if a.field == first), None)
    if key is None or len(state.postings.get(key, ())) < 2:
        return state, False
    data = dict(state.postings)
    data[key] = data[key][:-1]
    return replace(state, postings=replace(state.postings, lists=data)), True


def scoring(arm, trial, raw, compressed, old, new, key, report, errors, candidate, personal):
    def count(q, family, variant, method, out, valid, changed, millis, scans, damaged=False):
        status = out.status if out else "pass"
        ok = grade(out, q, valid)
        got = bool(out and out.status == "answer")
        if variant == "closed":
            ok = bool(valid and out and not got and not out.sources and out.status == "missing")
        genuine = bool(
            variant == "blocked"
            and ok
            and got
            and out.discovered > 1
            and out.visits[0] == 0
            and len(set(out.probes[: out.discovered])) > 1
        )
        report.append(
            {
                "arm": arm,
                "size": key[1],
                "method": method,
                "intervention": variant,
                "family": family,
                "contrast": (key[0], family),
                "side": key[2],
                "passed": ok,
                "status": status,
                "should_answer": q.status == "answer" and variant != "closed",
                "cue_correct": valid,
                "edited": changed,
                "false_answer": got and not ok,
                "rescued": genuine,
                "probes": len(out.probes) if out else 0,
                "visits": sum(out.visits) if out else 0,
                "examined": sum(s.examined for s in scans),
                "damaged": damaged,
                "detected": any(s.integrity == "damaged" for s in scans),
                "ms": millis,
            }
        )
        reason = (arm, method, variant, family)
        if not ok and reason not in errors:
            errors[reason] = {
                "arm": arm,
                "method": method,
                "variant": variant,
                "family": family,
                "key": key,
                "utterance": q.text,
                "expected": (q.status, q.value, q.sources),
                "actual": status,
                "value": out.value if out else "",
                "sources": out.sources if out else (),
                "path": out.probes if out else (),
                "visits": out.visits if out else (),
                "cue_valid": valid,
            }

    def compare(q, family, variants, branch):
        for method, backend, entries in branch:
            state, focus, changed = parse(backend, entries, trial.day, q, arm)
            valid = correct_cues(backend, focus, q)
            if method == "replay":
                t = perf_counter()
                out = (
                    old.retrieve(state, focus, mode="checked")
                    if focus and not focus.habit
                    else None
                )
                count(
                    q,
                    family,
                    "intact",
                    method,
                    out,
                    valid,
                    changed,
                    (perf_counter() - t) * 1000,
                    (),
                )
                continue
            state = index(state)
            first = None
            for variant in variants:
                tested = state
                mask = ()
                damaged = False
                if variant == "blocked" and first:
                    mask = (first,)
                elif variant == "closed" and focus:
                    mask = tuple(c.field for c in focus.anchors)
                elif variant == "partial" and focus:
                    tested, damaged = perturb(state, focus, first)
                scans = []
                t = perf_counter()
                if not focus or focus.habit:
                    out = None
                elif method == "walk":
                    out = old.retrieve(tested, focus, mode="walk", mask=mask, batch=3)
                else:
                    out, _ = walk(backend, tested, focus, mask=mask, batch=3, scans=scans)
                dt = (perf_counter() - t) * 1000
                if variant == "intact" and out and out.probes:
                    first = out.probes[0]
                count(q, family, variant, method, out, valid, changed, dt, scans, damaged)

    # Old methods replay the same sequence through the original reader. Joint
    # only changes the index and search. The language candidate, when enabled,
    # sees each observation independently and cannot inherit an old parse.
    branch = [("replay", old, raw), ("walk", old, compressed), ("joint", new, compressed)]
    if candidate is not None:
        branch.append(("trained", candidate, personal))
    for q in trial.queries:
        options = ("intact", "blocked", "closed") if q.status == "answer" else ("intact",)
        compare(q, q.group, options, branch)

    first = trial.queries[0]
    for event, expected, family in (
        (trial.rival, "ambiguous", "contradiction"),
        (trial.absent_field, "unverified", "incomplete"),
    ):
        forks = [(method, net, admit(net, state, event, arm)[0]) for method, net, state in branch]
        compare(
            replace(first, status=expected, sources=(), value=""),
            family,
            ("intact", "partial"),
            forks,
        )

    def remove(state):
        return replace(
            state,
            rows=tuple(e for e in state.rows if e.turn != trial.source),
            postings=None,
            habits=(),
            focus=None,
            previous=0,
        )

    forks = [(method, net, remove(state)) for method, net, state in branch if method != "replay"]
    compare(
        replace(first, status="missing", sources=(), value=""), "withdrawn", ("removed",), forks
    )


def summarize(records):
    groups = defaultdict(list)
    for record in records:
        key = tuple(record[k] for k in ("arm", "size", "method", "intervention"))
        groups[key].append(record)
    result = []
    for (arm, size, method, mode), items in sorted(groups.items()):
        stats = Counter()
        classes = defaultdict(Counter)
        pairs = defaultdict(list)
        for row in items:
            stats["n"] += 1
            for name in (
                "passed",
                "should_answer",
                "cue_correct",
                "edited",
                "false_answer",
                "rescued",
                "damaged",
                "detected",
            ):
                stats[name] += int(row[name])
            stats["budget"] += row["status"] == "budget"
            subset = classes[row["family"]]
            subset["n"] += 1
            subset["passed"] += row["passed"]
            if row["should_answer"] and row["family"] in ("pair", "calendar", "weather"):
                pairs[row["contrast"]].append(row)
        if any(sorted(r["side"] for r in pair) != [0, 1] for pair in pairs.values()):
            raise ValueError("incomplete counterfactual pair")
        # The category probe holds the companion fixed. Only the three
        # outcome probes count toward the two-different-answers metric.
        stats.update(
            pairs=len(pairs), both=sum(all(r["passed"] for r in x) for x in pairs.values())
        )
        costs = {}
        for name in ("visits", "probes", "ms", "examined"):
            if name == "examined" and method not in ("joint", "trained"):
                continue
            values = sorted(row[name] for row in items)
            costs["mean_" + name] = round(mean(values), 4)
            costs["p95_" + name] = round(values[math.ceil(0.95 * len(values)) - 1], 4)
        result.append(
            dict(
                arm=arm,
                noise=size,
                method=method,
                condition=mode,
                **stats,
                **costs,
                groups=classes,
            )
        )
    return result


@torch.inference_mode()
def run(split, tag, reader_name):
    path = output(tag)
    scenario = freeze(split)
    hashes = proof(reader_name, "trace_context_eval")
    audited = overlap(reader_name)
    model = load_base(capacity=max(SIZES) + 8, verify=True)
    new = TraceBank.from_bank(model)
    trained = TraceBank.from_bank(model, reader=reader_name) if reader_name else None
    ledgers, records, errors = [], [], {}
    start = perf_counter()
    for key, trial in streams(split):
        for arm in ("structured", "spoken"):
            t = perf_counter()
            state, ledger = archive(model, trial.history, arm)
            build = perf_counter() - t
            buf = io.BytesIO()
            torch.save(dump(model, state), buf)
            size = buf.tell()
            buf.seek(0)
            reopened = load(
                model, torch.load(buf, map_location="cpu", weights_only=True), state.day, state.turn
            )
            restored = reopened
            names = len(restored.postings)
            personal = None
            additional = {}
            if trained is not None:
                t = perf_counter()
                second, additional = archive(trained, trial.history, arm)
                additional["seconds"] = round(perf_counter() - t, 4)
                blob = io.BytesIO()
                torch.save(dump(trained, second), blob)
                additional["bytes"] = blob.tell()
                blob.seek(0)
                personal = load(
                    trained,
                    torch.load(blob, map_location="cpu", weights_only=True),
                    second.day,
                    second.turn,
                )
                del second, blob
            ledgers.append(
                dict(
                    key=key,
                    arm=arm,
                    trained=additional,
                    bytes=size,
                    replay_seconds=round(build, 4),
                    sketch_bytes=16 * len(restored.rows),
                    receipt_bytes=12 * names,
                    question_tokens=sum(len(model.basis.ids(q.text)) for q in trial.queries),
                    **ledger,
                )
            )
            scoring(
                arm, trial, state, restored, model, new, key, records, errors, trained, personal
            )
            print(key, arm, ledger, "seconds", round(perf_counter() - start, 1), flush=True)
    scores = summarize(records)
    if proof(reader_name, "trace_context_eval") != hashes:
        raise ValueError("evaluation code or checkpoint changed")
    save(
        path,
        {
            "frozen": scenario,
            "provenance": hashes,
            "reader": reader_name,
            "reader_overlap": audited,
            "tokenizer": model.identity,
            "threads": torch.get_num_threads(),
            "summaries": scores,
            "histories": ledgers,
            "failures": list(errors.values()),
            "seconds": round(perf_counter() - start, 2),
            "scope": (
                "Authored counterfactual histories with high posting overlap. Structured supplies field labels. "
                "Spoken reads each utterance through occasion_dialogue.resolve. Replay reads every original sentence "
                "once per fork set and activates unrestricted postings, not an LLM full-context baseline. Walk and joint "
                "reload the same compact weights without the input tape. Trained repeats writes and reads with the opt-in language head. Strict includes the requested field, all cue "
                "addresses, exact delivered value, sources and per-field witnesses. The conflicting observation and the "
                "one lacking the requested field are two separate forks. Damage drops only the newest posting id from "
                "the normal first entry. Latency covers lookup, decoding and receipt checks, excluding utterance parsing "
                "and index build. Extra index sizes count numeric data only, not Python containers. No other web experts."
            ),
        },
    )
    for row in scores:
        if row["arm"] == "spoken" and row["noise"] == max(SIZES):
            print(
                {
                    k: row[k]
                    for k in (
                        "method",
                        "condition",
                        "passed",
                        "n",
                        "false_answer",
                        "both",
                        "pairs",
                        "rescued",
                        "mean_visits",
                    )
                }
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=("dev", "test"))
    parser.add_argument("tag")
    parser.add_argument("--reader-name")
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
