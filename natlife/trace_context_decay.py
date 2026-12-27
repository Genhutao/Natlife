"""Intervene on memory strength, conflicting edits, elapsed time and distraction.

Numeric event fields hold content constant and isolate forgetting. A gap in
turn numbers models intervening traffic for a learned duration curve. It does
not stand in for actually replayed competing memories, which have their own
stress suite.
"""

import argparse
from collections import Counter

import torch

from .occasion_bank import Focus
from .occasion_model import Reading
from .trace_context import load
from .trace_context_audit import freeze, output, save
from .trace_context_cases import CHRONOLOGY, RUNS, repeat
from .trace_context_report import report


def archive(bank, sequence, condition):
    state = None
    today = sequence.day
    high = condition == "high"
    for turn, entry in enumerate(sequence.history, 1):
        state, _ = bank.step(
            state, None, entry.day, turn, parsed=entry.control, impact=0.95 if high else 0.50
        )
    if condition == "conflict":
        # The effective date and time since the last admission equal those
        # of single. Revoke just the named food and retain the same companion.
        update = Reading("amend", "none", -1, 0, 0, ("", "", sequence.other, "", ""), 0.99, ())
        state, out = bank.step(state, None, today, state.turn + 1, parsed=update, impact=0.50)
        if out is None or out.displaced != (1,):
            raise ValueError("failed to register a conflict")
    return state


def query(bank, state, seq, condition, age, load_steps):
    turn = state.turn + load_steps + 1
    day = state.day + age
    current = bank.advance(state, day, turn)
    anchors = (bank.cell("person", seq.who, turn), bank.cell("day", str(seq.day), turn))
    dated = bank.retrieve(current, Focus("food", anchors, turn, day))
    habit = bank.retrieve(current, Focus("food", anchors[:1], turn, day, habit=True))
    refs = (1, 2) if condition == "conflict" else (seq.supports[-1],)
    goal = seq.other if condition == "conflict" else seq.food
    rows = tuple(x for x in current.rows if x.happened == seq.day)
    if len(rows) > 1:
        raise ValueError("unexpected multiple target dates")
    retained = bool(rows)
    known = bool(dated.value == goal and dated.sources == refs)
    stable = bool(
        condition == "spaced" and habit.value == seq.food and habit.sources == seq.supports
    )
    return {
        "n": 1,
        "retained": int(retained),
        "readable": int(known),
        "silent_trace": int(retained and not dated.value),
        "expired": int(not retained),
        "wrong_dated": int(bool(dated.value) and not known),
        "habit": int(stable),
        "wrong_habit": int(bool(habit.value) and not stable),
        "reverted": int(condition == "conflict" and dated.value == seq.food),
    }


@torch.inference_mode()
def run(split, tag):
    output_file = output(tag)
    fixed = freeze(split)
    before = report(None, "trace_context_decay")
    net = load(capacity=72, verify=True)
    totals = {}
    for n in range(RUNS[split]):
        for swap in (0, 1):
            for condition in ("single", "high", "conflict", "spaced"):
                seq = repeat(split, n, "spaced" if condition == "spaced" else "single", swap)
                diary = archive(net, seq, condition)
                for age in CHRONOLOGY:
                    for load_steps in (0, 384, 768, 1024, 2048):
                        key = condition, age, load_steps
                        stats = totals.setdefault(key, Counter())
                        stats.update(query(net, diary, seq, condition, age, load_steps))
    if report(None, "trace_context_decay") != before:
        raise ValueError("duration model changed during evaluation")
    rows = [
        dict(condition=k, age=d, intervening_turns=n, **c)
        for (k, d, n), c in sorted(totals.items())
    ]
    save(
        output_file,
        {
            "frozen": fixed,
            "provenance": before,
            "rows": rows,
            "scope": "Structured synthetic inputs only. High salience is assigned, not predicted from language. Conflicts use an explicit correction. Traffic is a gap in turn numbers. Silent trace means a numeric event survives beneath the read threshold, and is not evidence of a conscious impression. Aged snapshots are independent forks.",
        },
    )
    for row in rows:
        if row["age"] in (1, 24) and row["intervening_turns"] in (0, 1024):
            print(row, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=("dev", "test"))
    parser.add_argument("tag")
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
