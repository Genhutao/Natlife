"""Audit immediate edits, independent non-edit controls and old dialogue sessions."""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from unittest.mock import patch

import torch

from . import occasion_verify_audit as previous
from . import occasion_verify_transfer_audit as transfer
from .continual import digest
from .neural_dialogue import restore
from .occasion_link import load
from .trace_context import TraceBank
from .trace_context_audit import ROOT, output, save
from .trace_context_dialogue import hear as current_hear
from .trace_context_open import evaluate, stories
from .trace_context_regression import suite
from .trace_context_repair import attach
from .trace_context_repair import hear as amended_hear
from .trace_context_repair_cases import corrections, observation
from .trace_context_repair_fit import excluded, materials
from .trace_context_report import report


def audit(reader, edits):
    files = report(
        reader, "trace_context_open", "trace_context_repair_eval", "trace_context_repair"
    )
    d = restore(edits)
    path = ROOT / "results" / ("train_" + edits + ".json")
    stats = json.loads(path.read_text(encoding="utf8"))
    live = digest(ROOT / "adapters" / (edits + ".pt"))
    ledger = d["hashes"].numpy()
    reserved = excluded()
    if (
        stats["sha256"] != live
        or stats["sources"] != materials()
        or sha256(ledger).hexdigest() != stats["ledger"]
        or any(x.tobytes() in reserved for x in ledger)
    ):
        raise ValueError("changed model or benchmark overlap")
    files["checkpoints"][edits] = live
    files["edit_manifest"] = digest(path)
    files["ledger"] = {"unique": len(ledger), "reserved": len(reserved), "intersections": 0}
    return files


def lines():
    negatives = set()
    for i, case in enumerate(corrections()):
        yield "edit", case, case.old, case.claim
        if i % 2 == 1:
            # An explicit rejected value that never appeared in this event.
            yield "mismatch", case, case.other, case.claim
        for text in case.reject:
            key = case.field, case.old, text
            if key not in negatives:
                negatives.add(key)
                yield "decline", case, case.old, text


def isolated(bank, callback):
    totals, records = defaultdict(Counter), []
    for arm, case, value, text in lines():
        original, old_reply = bank.step(
            None, None, 702747, 1, parsed=observation(case.field, value)
        )
        if old_reply is None or not original.rows:
            raise ValueError("missing control")
        state, reply = callback(bank, original, text, 702747, 2)
        old = original.rows[-1]
        after = state.rows[-1]
        changes = {
            cell.field
            for cell in after.cells
            if not old.get(cell.field) or old.get(cell.field).address != cell.address
        }
        written = after.turn != old.turn or len(state.rows) != len(original.rows)
        cell = after.get(case.field)
        actual = bank.decode(cell) if cell else ""
        witnessed = bool(
            cell
            and cell.witnesses == (2,)
            and cell.old == (1,)
            and reply
            and reply.details.get("event") == "amend"
            and reply.sources == (2,)
        )
        if arm == "edit":
            ok = written and actual == case.amended and changes == {case.field} and witnessed
        else:
            ok = not written and actual == value and not changes
        totals[arm].update(
            n=1,
            correct=int(ok),
            writes=int(written),
            bad_write=int(written and not ok),
        )
        records.append(
            {
                "arm": arm,
                "field": case.field,
                "prior": value,
                "line": text,
                "actual": actual,
                "target": case.amended if arm == "edit" else value,
                "ok": ok,
                "written": written,
                "edits": sorted(changes),
                "message": reply.text if reply else "",
                "source": reply.sources if reply else (),
                "old": cell.old if cell else (),
            }
        )
    return {"counts": totals, "rows": records}


def open_dialogue(net, callback, ledger):
    totals, rows = Counter(), []
    for n, (kind, story) in enumerate(stories()):
        batch = evaluate(n, kind, story, net, callback, ledger)
        rows.extend(batch)
        totals.update(sessions=1, complete=int(all(r["ok"] for r in batch)))
    for r in rows:
        totals.update(
            lines=1,
            passed=int(r["ok"]),
            observations=int(not r["query"]),
            admitted=int(not r["query"] and r["ok"]),
            questions=int(r["query"]),
            answered=int(r["query"] and r["ok"]),
            wrong_answer=int(r["wrong_answer"]),
            question_write=int(r["query"] and r["changed"]),
        )
    return {"counts": totals, "rows": rows}


def regress(original, candidate):
    totals = defaultdict(lambda: defaultdict(Counter))
    changes = []
    for group, name, words, evaluate_fn, args in suite():
        readings = []
        for kind, bank, callback in (
            ("standard", original, current_hear),
            ("edit", candidate, amended_hear),
        ):
            with patch.object(previous, "hear", callback), patch.object(transfer, "hear", callback):
                out = evaluate_fn(bank, *args)["rows"]
            readings.append(out)
            totals[group][kind].update(
                n=len(out),
                correct=sum(r["correct"] for r in out),
                wrong=sum(r["wrong_answer"] for r in out),
                writes=sum(r["changed"] for r in out),
            )
        for line, before, after in zip(words, *readings, strict=True):
            if before != after:
                changes.append(
                    {
                        "group": group,
                        "session": name,
                        "line": line,
                        "before": before,
                        "after": after,
                    }
                )
    return {"groups": totals, "changes": changes}


@torch.inference_mode()
def run(tag, reader, edits):
    path = output(tag)
    start = audit(reader, edits)
    base = load(capacity=72, verify=True)
    model = TraceBank.from_bank(base, reader=reader)
    candidate = attach(TraceBank.from_bank(base, reader=reader), edits)
    ledger = {x.tobytes() for x in restore(edits)["hashes"].numpy()}
    reports = {}
    for arm, net, callback in (
        ("standard", model, current_hear),
        ("edit", candidate, amended_hear),
    ):
        controls = isolated(net, callback)
        ordinary = open_dialogue(net, callback, ledger)
        reports[arm] = {"controlled": controls, "open": ordinary}
        print(arm, controls["counts"], ordinary["counts"], flush=True)
    old = regress(model, candidate)
    if audit(reader, edits) != start:
        raise ValueError("changed repair evaluator")
    print("regression changes", len(old["changes"]), flush=True)
    save(
        path,
        {
            "provenance": start,
            "arms": reports,
            "regression": old,
            "scope": (
                "Every positive or negative control starts with an isolated typed episode, then uses a "
                "natural-language edit or a distractor. Only one named field may change and the displaced "
                "value must have a witness. Mismatch pairs share the exact same prompt with a conflicting prior. "
                "Repeated histories are not independent samples. Natural dialogues are previously seen "
                "development materials excluded from training, retained to measure regression. No live user data."
            ),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--reader", required=True)
    parser.add_argument("--edits", required=True)
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
