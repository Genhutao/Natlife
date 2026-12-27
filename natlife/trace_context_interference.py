"""A non-meal capacity test with actual writes on many dates.

The two histories share every typed observation except the focal feeling on
three dates. Other people report both feelings on those very same dates and
on sixteen later dates. This is a structural test, not emotional understanding.
"""

import argparse
import io
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256

import torch

from .occasion_bank import Focus
from .occasion_link import load as load_base
from .occasion_model import Reading
from .occasion_state import dump, load
from .trace_context import TraceBank
from .trace_context_audit import output, save
from .trace_context_report import report

WORLDS = (
    ("蒋年", "宋萍", "柳星", "荷池桥", "青石亭", "苇子巷", "排练", "紧张", "放松"),
    ("阮真", "常浩", "周曼", "兴华街", "朝云馆", "鹿鸣台", "画画", "轻松", "委屈"),
    ("沈桐", "林悦", "黄群", "安溪路", "西山口", "枣圃楼", "散步", "兴奋", "失落"),
    ("云竹", "柳芯", "吴进", "水泽里", "彩灯巷", "眉泉园", "唱歌", "忐忑", "高兴"),
)


def timeline(world, swap):
    who, second, third, where, site, other, verb, a, b = world
    for day in (0, 2, 4):
        # Two individually supported conditions with an unsupported cross.
        yield day, (who, where, "", verb, (a, b)[swap])
        yield day, (second, site, "", verb, a)
        yield day, (third, other, "", verb, b)
    for day in range(5, 21):
        # Ninety-six other witnessed activities, not a turn counter jump.
        for k in range(6):
            yield day, (f"旁客{k}", f"湖滨{day}号", "", verb, (a, b)[k % 2])


def record(bank, world, swap):
    diary = None
    history = sha256()
    origin = 716011
    counts = Counter()
    for i, (day, operands) in enumerate(timeline(world, swap), 1):
        history.update(repr((day, operands)).encode("utf8"))
        row = Reading("record", "none", -1, 0, 0, operands, 0.99, ())
        diary, answer = bank.step(diary, None, origin + day, i, parsed=row)
        if not answer or answer.status != "record":
            raise ValueError("failed to admit an observation")
        counts["peak_fast"] = max(counts["peak_fast"], len(diary.rows))
        counts["peak_slow"] = max(counts["peak_slow"], len(diary.habits))
    counts.update(
        admissions=i,
        intervening=i - 9,
        fast=len(diary.rows),
        slow=len(diary.habits),
        parameters=diary.count(),
        surviving_initial=sum(e.turn <= 9 for e in diary.rows),
    )
    buffer = io.BytesIO()
    torch.save(dump(bank, diary), buffer)
    counts["profile_bytes"] = buffer.tell()
    buffer.seek(0)
    restored = load(bank, torch.load(buffer, weights_only=True, map_location="cpu"), diary.day, i)
    if restored.focus or restored.previous or restored.pending:
        raise ValueError("restored a short-term prompt")
    return restored, counts, history.hexdigest()


def ask(bank, state, world, variant, age):
    who, second, _, where, site, *_ = world
    if variant == "removed":
        state = replace(state, habits=())
    if variant == "only_slow":
        state = replace(state, rows=(), postings=None)
    when = 716011 + 4 + age
    turn = state.turn + 1
    viewed = bank.advance(state, when, turn)
    cues = (who, site) if variant == "crossed" else (who, where)
    if variant == "other":
        cues = second, site
    anchors = tuple(bank.cell(k, v, turn) for k, v in zip(("person", "place"), cues, strict=True))
    return bank.retrieve(viewed, Focus("feeling", anchors, turn, when, habit=True))


@torch.inference_mode()
def run(tag):
    path = output(tag)
    before = report(None, "trace_context_interference")
    base = load_base(capacity=72, verify=True)
    candidate = TraceBank.from_bank(base)
    totals, records = defaultdict(Counter), []
    for run_no, world in enumerate(WORLDS):
        for swap in (0, 1):
            for key, net in (("base", base), ("joint", candidate)):
                current, counts, history = record(net, world, swap)
                if counts["peak_fast"] > 72 or counts["peak_slow"] > 96:
                    raise ValueError("exceeded profile capacity")
                details = {}
                for variant, age in (
                    ("normal", 16),
                    ("normal", 24),
                    ("only_slow", 24),
                    ("removed", 24),
                    ("other", 24),
                    ("crossed", 24),
                    ("expired", 900),
                ):
                    out = ask(net, current, world, variant, age)
                    positive = variant in ("normal", "only_slow", "other")
                    goal = world[-2] if variant == "other" else world[-2 + swap]
                    support = (2, 5, 8) if variant == "other" else (1, 4, 7)
                    value_match = (
                        out.status == "answer" and out.value == goal and out.sources == support
                    )
                    no_claim = out.status == "missing" and not (out.value or out.sources)
                    correct = value_match if positive else no_claim
                    trace_ok = (
                        positive
                        and value_match
                        and dict(out.trace) == {k: support for k in ("feeling", "person", "place")}
                    )
                    tag_key = f"{variant}_{age}"
                    totals[f"{key}_{tag_key}"].update(
                        n=1,
                        correct=int(correct),
                        wrong=int(bool(out.value) and not correct),
                        full_provenance=int(trace_ok),
                        answer=int(bool(out.value)),
                    )
                    details[tag_key] = {
                        "status": out.status,
                        "value": out.value,
                        "sources": out.sources,
                        "correct": correct,
                        "trace": out.trace,
                    }
                records.append(
                    {
                        "world": run_no,
                        "swap": swap,
                        "model": key,
                        "counts": counts,
                        "digest": history,
                        "probes": details,
                    }
                )
                print(run_no, swap, key, counts, details["normal_24"]["status"], flush=True)
    if before != report(None, "trace_context_interference"):
        raise ValueError("evaluator or checkpoint changed")
    save(
        path,
        {
            "provenance": before,
            "summary": totals,
            "records": records,
            "scope": (
                "Structural, typed non-meal experiences. Four hand-authored scenarios, two alternative feelings, "
                "three focal dates, competing witnesses and 96 actual later records over sixteen days. An "
                "in-memory weights-only profile round trip precedes every probe group. Correct counts value "
                "and exact joint sources or an explicit absence, with fieldwise trace reported separately. "
                "This does not test reading emotional expressions, predicting salience or sharing a human emotion."
            ),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
