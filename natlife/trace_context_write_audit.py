"""Audit all 3,850 stress observations against actual admissions, by operand.

This diagnostic consumes a frozen test set after the first evaluation. It
does not optimize a model, export sentences or expose evaluation entities
to a training generator. Breakdown by syntax is confined to this report.
"""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256

import torch

from .continual import digest
from .occasion_link import load
from .occasion_model import PERIODS, WEATHER
from .trace_context import TraceBank
from .trace_context_audit import ROOT, freeze, output, save
from .trace_context_cases import SIZES, meal, streams
from .trace_context_eval import admit
from .trace_context_report import report


def operands(frame, day):
    if frame is None:
        return {}
    values = frame.attrs()
    if frame.period:
        values["period"] = PERIODS[frame.period]
    if frame.weather:
        values["weather"] = WEATHER[frame.weather]
    values["day"] = str(day - max(0, frame.days_ago))
    return values


def mismatch(expected, actual):
    errors = []
    for field in sorted(set(expected) | set(actual)):
        if field not in actual:
            errors.append(field + ".missing")
        elif field not in expected:
            errors.append(field + ".extra")
        elif actual[field] != expected[field]:
            if actual[field] in expected[field]:
                errors.append(field + ".short")
            elif expected[field] in actual[field]:
                errors.append(field + ".long")
            else:
                errors.append(field + ".other")
    return tuple(errors)


def style_of(item):
    reading = item.control
    a, b, c, *_ = reading.words
    return next(
        k
        for k in range(3)
        if meal(item.day, a, b, c, reading.period, reading.weather, "test", k).text == item.text
    )


def evaluate(net, item, state, outcome):
    expected = operands(item.control, item.day)
    event = outcome.status if outcome else "skip"
    admitted = event == "record"
    fields = {}
    if admitted:
        codes = net.unpack(item.control, item.day, state.turn, True)
        observed = state.rows[-1]
        actual = {c.field: c for c in observed.cells}
        # Decode only changed operands. Correctness is determined by the real
        # stored addresses, matching the archived sweep's criterion exactly.
        fields = {
            k: (expected[k] if k in codes and codes[k].address == c.address else net.decode(c))
            for k, c in actual.items()
        }
        correct = observed.values() == frozenset(c.address for c in codes.values())
    else:
        correct = False
    report = {"event": event, "ok": correct, "admitted": admitted, "style": style_of(item)}
    if correct:
        return report
    report["observed_errors"] = mismatch(expected, fields) if admitted else ()
    report["reader"] = {}
    for name, head in (("primary", net.reader), ("clause", net.clause)):
        result = head.read(item.text)
        errors = mismatch(expected, operands(result, item.day)) if result else ()
        report["reader"][name] = {
            "action": result.action if result else "none",
            "errors": errors,
            "score": round(result.confidence, 6) if result else 0,
            "exact": bool(result and result.action == "record" and not errors),
        }
    gate, score = net.pivot.decide(item.text)
    control = net.verify.infer(item.text)
    hint = net.hint.infer(item.text)
    inquiry = net.context_reader.read(item.text)
    report["pivot"] = gate if score >= 0.7 else "low_confidence"
    report["verification"] = control.act if control else "defer"
    report["concept"] = hint.mode if hint else "none"
    report["question"] = inquiry.action if inquiry.frame else "defer"
    a = report["reader"]["primary"]
    if admitted:
        reason = "stored_partial"
    elif inquiry.frame is not None:
        reason = "query_claim"
    elif control and control.act == "block" and control.confidence >= 0.94:
        reason = "verification_block"
    elif gate != "new" or score < 0.7:
        reason = "pivot"
    elif a["action"] != "record":
        reason = "primary_action"
    elif a["score"] < 0.78:
        reason = "primary_uncertain"
    else:
        reason = "other_dispatch_or_write"
    report["reason"] = reason
    return report


def summarize(rows):
    counters = defaultdict(Counter)
    for row in rows:
        key = "full" if row["ok"] else ("partial" if row["admitted"] else "no_record")
        for group in ("all", "style_" + str(row["style"])):
            counters["admission_" + group][key] += 1
        if row["ok"]:
            continue
        counters["reason"][row["reason"]] += 1
        counters["event"][row["event"]] += 1
        if row["admitted"]:
            counters["stored_operand"].update(row["observed_errors"])
            counters["stored_combination"]["+".join(row["observed_errors"])] += 1
        for attr in ("pivot", "verification", "concept", "question"):
            counters[attr][row[attr]] += 1
        for name, read in row["reader"].items():
            score = read["score"]
            bucket = "high" if score >= 0.95 else ("medium" if score >= 0.78 else "low")
            counters[name + "_action"][read["action"]] += 1
            counters[name + "_on_" + key]["exact" if read["exact"] else "incorrect"] += 1
            counters[name + "_operand"].update(read["errors"])
            counters[name + "_quality"][bucket + ("_exact" if read["exact"] else "_miss")] += 1
        a, b = (row["reader"][h] for h in ("primary", "clause"))
        counters["reader_agreement"][
            ("hit" if a["exact"] else "miss") + "_" + ("hit" if b["exact"] else "miss")
        ] += 1
    return counters


@torch.inference_mode()
def run(tag, reader, sweep):
    path = output(tag)
    if not sweep.isalnum():
        raise ValueError("bad source tag")
    previous = ROOT / "results" / ("trace_context_" + sweep + ".json")
    payload = json.loads(previous.read_text(encoding="utf8"))
    if payload["reader"] != reader or payload["frozen"]["split"] != "test":
        raise ValueError("wrong source")
    before = report(reader, "trace_context_write_audit", "trace_context_eval")
    for family in ("files", "checkpoints"):
        if not all(
            before[family][key] == value for key, value in payload["provenance"][family].items()
        ):
            raise ValueError("not the original candidate")
    wanted = {
        tuple(x["key"]): x["trained"]
        for x in payload["histories"]
        if x["arm"] == "spoken" and x["key"][1] == max(SIZES)
    }
    net = TraceBank.from_bank(load(capacity=max(SIZES) + 8, verify=True), reader=reader)
    all_rows, unique, hashes = [], {}, []
    for key, trial in streams("test"):
        if key not in wanted:
            continue
        state = None
        group = []
        h = sha256()
        for i, obs in enumerate(trial.history, 1):
            state, reply = admit(net, state, obs, "spoken")
            row = evaluate(net, obs, state, reply)
            row["position"] = (*key, i)
            row["focal"] = int(trial.source == i)
            h.update(json.dumps(row, ensure_ascii=False, sort_keys=True).encode("utf8"))
            unique.setdefault(obs.text, row)
            all_rows.append(row)
            group.append(row)
        stats = wanted[key]
        if (
            len(group) != stats["attempted"]
            or sum(x["ok"] for x in group) != stats["full_writes"]
            or len(state.rows) != stats["retained"]
        ):
            raise ValueError("failed to reproduce original admission counts")
        hashes.append({"key": key, "digest": h.hexdigest(), "full": sum(r["ok"] for r in group)})
        print(key, hashes[-1], flush=True)
    if (
        len(hashes) != len(wanted)
        or report(reader, "trace_context_write_audit", "trace_context_eval") != before
    ):
        raise ValueError("missing or changed histories")
    save(
        path,
        {
            "provenance": before,
            "frozen": freeze("test"),
            "source": digest(previous),
            "source_name": previous.name,
            "histories": hashes,
            "rows": len(all_rows),
            "distinct": len(unique),
            "observations": summarize(all_rows),
            "deduplicated": summarize(unique.values()),
            "target_rows": summarize([r for r in all_rows if r["focal"]]),
            "failures": [r for r in all_rows if not r["ok"]],
            "scope": (
                "Post-evaluation diagnostic. Both counterfactual branches are counted, with a separate first-"
                "occurrence exact-string deduplication. Stored errors compare real numeric outputs against "
                "typed controls. An operand can fail together with other operands. Missing-write reasons "
                "are diagnoses from independent model outputs in dispatch order rather than proof of causality. "
                "No held-out sentences, target operands, answers or cue values are exported as training records."
            ),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--reader", required=True)
    p.add_argument("--sweep", required=True)
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
