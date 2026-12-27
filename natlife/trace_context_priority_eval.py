"""Evaluate priority arbitration on untrained scope boundaries."""

import argparse
from collections import Counter

import torch

from .occasion_link import load
from .trace_context import TraceBank
from .trace_context_audit import ROOT, output, save
from .trace_context_priority import propose
from .trace_context_priority_cases import CASES


def run(tag, reader="n1_trace_context_a"):
    path = output(tag)
    torch.set_num_threads(1)
    bank = TraceBank.from_bank(load(capacity=72, verify=True), reader=reader)
    totals = Counter()
    rows = []
    for name, session in CASES:
        state = None
        for turn, line in enumerate(session, 1):
            before = len(state.rows) if state else 0
            result = propose(bank, state, line.text, 730015 + line.day, turn)
            if result is None:
                after, response = state, None
            else:
                after, response = result
            changed = bool(after and len(after.rows) != before)
            expected_write = line.event == "record"
            expected_answer = line.event == "answer"
            event = response.details.get("event") if response else "skip"
            value = response.text if response else ""
            ok = (
                (changed and expected_write and event == "record")
                or (not changed and not expected_write)
            )
            if expected_answer:
                ok = not changed and event == "skip"
            totals.update(
                turns=1, passed=int(ok), writes=int(changed),
                forbidden_write=int(changed and not expected_write),
                expected_records=int(expected_write),
                expected_answers=int(expected_answer),
            )
            rows.append({
                "session": name, "turn": turn, "text": line.text,
                "expected": line.event, "event": event, "changed": changed,
                "message": value, "ok": ok,
            })
            state = after
    save(path, {
        "reader": reader,
        "counts": totals,
        "rows": rows,
        "scope": (
            "Untrained, developer-authored arbitration cases. The probe has no "
            "weights and only invokes the existing two event readers plus the "
            "ordinary numeric diary path. It is not a language benchmark and "
            "does not measure the preference model."
        ),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--reader", default="n1_trace_context_a")
    run(**vars(parser.parse_args()))
