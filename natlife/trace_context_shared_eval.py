"""Offline-only intervention on admission, with the serving path left unchanged."""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256

import torch

from .continual import digest
from .neural_dialogue import restore
from .occasion_dialogue import present
from .occasion_link import load
from .trace_context import TraceBank
from .trace_context_audit import ROOT, output, save
from .trace_context_cases import SIZES, streams
from .trace_context_dialogue import hear as ordinary
from .trace_context_eval import admit
from .trace_context_open import evaluate, stories
from .trace_context_regression import suite as legacy_suite
from .trace_context_report import report
from .trace_context_shared import SharedReader
from .trace_context_shared_cases import suite
from .trace_context_shared_fit import exclusions, materials
from .trace_context_write_audit import mismatch, operands
from .trace_context_write_controls import quality


def snapshot(reader, shared):
    files = report(
        reader,
        "trace_context_shared_eval",
        "trace_context_write_controls",
        "trace_context_write_audit",
        "trace_context_eval",
        "trace_context_open",
        "trace_context_shared",
        "trace_context_shared_cases",
        "trace_context_shared_fit",
        "trace_context_shared_lessons",
    )
    manifest = ROOT / "results" / ("train_" + shared + ".json")
    record = json.loads(manifest.read_text(encoding="utf8"))
    trained = restore(shared)
    sha = digest(ROOT / "adapters" / (shared + ".pt"))
    ledger = trained["hashes"].numpy()
    words, baseline = exclusions()
    if (
        record["sources"] != materials()
        or record["sha256"] != sha
        or record["ledger"] != sha256(ledger).hexdigest()
        or record["excluded_entities_sha256"] != sha256("\n".join(words).encode()).hexdigest()
        or any(v.tobytes() in baseline for v in ledger)
    ):
        raise ValueError("changed or contaminated model")
    files["checkpoints"][shared] = sha
    files["shared_manifest"] = digest(manifest)
    files["training_ledger"] = {
        "unique": len(ledger),
        "excluded": len(baseline),
        "entity_substrings": len(words),
        "overlap": 0,
    }
    return files


def prediction(net, text):
    # Record only when the joint reader predicts an explicit, semantically
    # grounded observation. No previous event, candidate or answer is read.
    frame = net.shared_reader.read(text)
    return frame if frame and frame.action == "record" else None


def write(net, prior, text, day, turn):
    item = prediction(net, text)
    if item is None:
        return None
    anchors = item.attrs()
    if not any(k in anchors for k in ("activity", "food")) and len(anchors) < 2:
        return None
    state, out = net.step(prior, None, day, turn, parsed=item)
    if out is not None and out.status == "record":
        return state, out
    return None


def hear(net, diary, text, day, turn, **kw):
    if kw.get("available", True) and not kw.get("forget", False):
        revised = write(net, diary, text, day, turn)
        if revised is not None:
            state, out = revised
            return state, present(net, state, out)
    return ordinary(net, diary, text, day, turn, **kw)


def sweep(regular, experiment, path):
    prior_report = json.loads(path.read_text(encoding="utf8"))
    reference = {tuple(r["position"]): r for r in prior_report["failures"]}
    counts = defaultdict(Counter)
    failures = []
    n = 0
    for key, trial in streams("test"):
        if key[1] != max(SIZES):
            continue
        state = other = None
        for i, obs in enumerate(trial.history, 1):
            n += 1
            before = admit(regular, state, obs, "spoken")
            current = quality(regular, before, obs)
            if (current != "full") != ((*key, i) in reference):
                raise ValueError("reproduction failed")
            override = write(experiment, other, obs.text, obs.day, i)
            if override is None:
                after = admit(experiment, other, obs, "spoken")
            else:
                after = override
            new = quality(experiment, after, obs)
            counts["paired"][current + "_to_" + new] += 1
            counts["route"]["new" if override is not None else "previous"] += 1
            if new != "full":
                actual = {}
                if new == "partial":
                    actual = {c.field: experiment.decode(c) for c in after[0].rows[-1].cells}
                mistakes = mismatch(operands(obs.control, obs.day), actual)
                counts["remaining"][new] += 1
                if new == "partial":
                    counts["fields"].update(mistakes)
                failures.append(
                    {
                        "position": (*key, i),
                        "before": current,
                        "after": new,
                        "override": override is not None,
                        "errors": mistakes if actual else (),
                    }
                )
            state, other = before[0], after[0]
        print("history", key, counts["paired"], flush=True)
    if n != prior_report["rows"]:
        raise ValueError("missing observations")
    return {
        "counts": counts,
        "failures": failures,
        "n": n,
        "source": digest(path),
        "source_name": path.name,
    }


def independent(regular, experiment):
    totals = defaultdict(lambda: defaultdict(Counter))
    failures = {}
    for case in suite():
        expected = case.expected
        day = 723700
        item = experiment.shared_reader.read(case.line)
        if item and item.action != "record":
            item = None
        old, reply = ordinary(regular, None, case.line, day, 1)
        next_state, new = hear(experiment, None, case.line, day, 1)
        for label, view, out in (
            ("original", old, reply),
            ("shared", next_state, new),
            ("alone", None, None),
        ):
            if label == "alone":
                wrote = bool(item)
                actual = operands(item, day) if item else {}
            else:
                wrote = bool(view and view.rows)
                actual = {c.field: regular.decode(c) for c in view.rows[-1].cells} if wrote else {}
            mistakes = mismatch(operands(expected, day), actual) if expected else ()
            exact = bool(wrote and not mistakes) if expected else not wrote
            stats = totals[label][case.kind]
            stats.update(n=1, passed=int(exact), writes=int(wrote), wrong=int(wrote and not exact))
            if not exact:
                failures.setdefault(
                    (label, case.kind),
                    {
                        "method": label,
                        "kind": case.kind,
                        "input": case.line,
                        "observed": actual,
                        "errors": mistakes,
                        "message": out.text if out else "",
                    },
                )
    return {"groups": totals, "examples": list(failures.values())}


def existing(standard, experiment, ledger):
    from unittest.mock import patch

    from . import occasion_verify_audit as previous
    from . import occasion_verify_transfer_audit as transfer

    totals = defaultdict(lambda: defaultdict(Counter))
    changes = []
    for group, name, words, fn, args in legacy_suite():
        arm = []
        for label, model, callback in (("old", standard, ordinary), ("shared", experiment, hear)):
            with patch.object(previous, "hear", callback), patch.object(transfer, "hear", callback):
                data = fn(model, *args)["rows"]
            arm.append(data)
            totals[group][label].update(
                n=len(data),
                passed=sum(r["correct"] for r in data),
                wrong=sum(r["wrong_answer"] for r in data),
                writes=sum(r["changed"] for r in data),
            )
        for phrase, old, new in zip(words, *arm, strict=True):
            if old != new:
                changes.append(
                    {"group": group, "name": name, "input": phrase, "old": old, "new": new}
                )
    opened = {}
    for label, model, fn in (("old", standard, ordinary), ("shared", experiment, hear)):
        records = []
        for n, (kind, session) in enumerate(stories()):
            records.extend(evaluate(n, kind, session, model, fn, ledger))
        opened[label] = {
            "lines": len(records),
            "passed": sum(r["ok"] for r in records),
            "question_write": sum(r["query"] and r["changed"] for r in records),
            "wrong": sum(r["wrong_answer"] for r in records),
            "queries_passed": sum(r["query"] and r["ok"] for r in records),
        }
    return {"groups": totals, "changes": changes, "open": opened}


@torch.inference_mode()
def run(tag, reader, shared, source):
    if not source.isalnum():
        raise ValueError("bad diagnostic id")
    path = output(tag)
    stamp = snapshot(reader, shared)
    previous = ROOT / "results" / ("trace_context_" + source + ".json")
    bank = load(capacity=max(SIZES) + 8, verify=True)
    regular = TraceBank.from_bank(bank, reader=reader)
    experiment = TraceBank.from_bank(bank, reader=reader)
    experiment.shared_reader = SharedReader.load(shared)
    ledger = {x.tobytes() for x in restore(shared)["hashes"].numpy()}
    fresh = independent(regular, experiment)
    for label, groups in fresh["groups"].items():
        print(label, dict(groups), flush=True)
    prior = existing(regular, experiment, ledger)
    print("changed", len(prior["changes"]), prior["open"], flush=True)
    repeated = sweep(regular, experiment, previous)
    if stamp != snapshot(reader, shared):
        raise ValueError("changed shared reader")
    save(
        path,
        {
            "provenance": stamp,
            "fresh": fresh,
            "regression": prior,
            "posthoc": repeated,
            "scope": (
                "Offline test of a joint writer, without modification to the deployed or original diary entry point. "
                "The first 3,850-row run motivated training. It is a post-hoc diagnostic after this point. The "
                "fresh positive/negative statements were frozen before this round. Every individual entity from "
                "the original and fresh worlds was denied in new training, regardless of pair membership. "
                "Original means trace-context with its existing read-only language head. Shared adds the writer. "
                "Alone is a one-sentence frame probe before persistence. Web dialogue and GPU are not measured."
            ),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--reader", required=True)
    p.add_argument("--shared", required=True)
    p.add_argument("--source", required=True)
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
