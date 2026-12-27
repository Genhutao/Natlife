"""Replay the same prior state with a single intervention on the verifier.

Only diagnostic controls. There is no production switch or test-time answer routing.
"""

import argparse
import json
from collections import Counter, defaultdict

import torch

from .continual import digest
from .occasion_link import load
from .trace_context import TraceBank
from .trace_context_audit import ROOT, output, save
from .trace_context_cases import SIZES, streams
from .trace_context_eval import admit
from .trace_context_report import report


def quality(bank, row, observation):
    state, out = row
    if not out or out.status != "record":
        return "no_record"
    expected = bank.unpack(observation.control, observation.day, state.turn, True)
    if state.rows[-1].values() == frozenset(x.address for x in expected.values()):
        return "full"
    return "partial"


def run(tag, reader, source):
    if not source.isalnum():
        raise ValueError("invalid report")
    path = output(tag)
    audit = ROOT / "results" / ("trace_context_" + source + ".json")
    inputs = json.loads(audit.read_text(encoding="utf8"))
    failed = {tuple(r["position"]): r for r in inputs["failures"]}
    before = report(
        reader, "trace_context_write_controls", "trace_context_write_audit", "trace_context_eval"
    )
    for key in ("files", "checkpoints"):
        if not all(before[key].get(k) == v for k, v in inputs["provenance"][key].items()):
            raise ValueError("changed candidate")
    primary = load(capacity=max(SIZES) + 8, verify=True)
    trained = TraceBank.from_bank(primary, reader=reader)
    muted = TraceBank.from_bank(primary)
    muted.context_reader = trained.context_reader
    muted.verify = None
    if not trained.verify or muted.verify is not None:
        raise ValueError("unexpected verification state")
    totals = defaultdict(Counter)
    cropped = Counter()
    histories = []
    for key, trial in streams("test"):
        if key[1] != max(SIZES):
            continue
        prior = None
        matched = 0
        for k, obs in enumerate(trial.history, 1):
            active = admit(trained, prior, obs, "spoken")
            initial = quality(trained, active, obs)
            held = failed.get((*key, k))
            if bool(held) != (initial != "full"):
                raise ValueError("non-reproducible field loss")
            muted_arm = admit(muted, prior, obs, "spoken")
            new = quality(muted, muted_arm, obs)
            totals["paired"][initial + "_to_" + new] += 1
            if held:
                matched += 1
                totals["reason_" + held["reason"]][new] += 1
                totals["old_verifier_" + held["verification"]][initial + "_to_" + new] += 1
                if initial == "partial":
                    target = obs.control.attrs()["food"]
                    actual = trained.decode(active[0].rows[-1].get("food"))
                    i = target.find(actual)
                    lost_tail = len(target) - i - len(actual)
                    if i < 0 or not (lost_tail or i):
                        raise ValueError("failure is not a cropped span")
                    totals["boundary"][f"left_{i}_right_{lost_tail}"] += 1
                    totals["target_length"][str(len(target))] += 1
                    cropped[target] += 1
            # Never feed the ablated state into a subsequent observation.
            prior = active[0]
        histories.append({"key": key, "failures": matched})
        print(key, matched, flush=True)
    if sum(x["failures"] for x in histories) != len(failed):
        raise ValueError("incomplete replay")
    if (
        report(
            reader,
            "trace_context_write_controls",
            "trace_context_write_audit",
            "trace_context_eval",
        )
        != before
    ):
        raise ValueError("candidate changed during run")
    save(
        path,
        {
            "source_name": audit.name,
            "source": digest(audit),
            "provenance": before,
            "histories": histories,
            "counts": totals,
            "distinct_cropped_operands": len(cropped),
            "counts_per_anonymous_cropped_operand": sorted(cropped.values(), reverse=True),
            "scope": (
                "One-step intervention from the same real pre-observation snapshot, never rolling forward the "
                "ablated result. Every one of the 3,850 rows is evaluated in both arms, so regressions on "
                "previously correct writes remain visible. Disabling the verifier is a diagnostic, not proposed "
                "for production. No operator, answer or entity specific to these histories is exported for training."
            ),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--reader", required=True)
    p.add_argument("--source", required=True)
    torch.set_num_threads(1)
    with torch.inference_mode():
        run(**vars(p.parse_args()))
