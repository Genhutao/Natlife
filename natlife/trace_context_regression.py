"""Replay the existing utterance suites with their original scoring functions."""

import argparse
from collections import Counter, defaultdict
from unittest.mock import patch

import torch

from . import occasion_verify_audit as previous
from . import occasion_verify_transfer_audit as transfer
from .occasion_holdout import cases
from .occasion_link import load
from .trace_context import TraceBank
from .trace_context_audit import output, save
from .trace_context_dialogue import hear
from .trace_context_report import overlap, report


def suite():
    for item in cases(815473):
        yield "public", item["id"], tuple(s for _, s in item["questions"]), transfer.public, (item,)
    for group, name, history, probes in previous.sequences(719315):
        yield group, name, tuple(p.line for p in probes), previous.trial, (history, probes)
    for name, line, probes in transfer.fresh(815473):
        yield "free", name, tuple(p.line for p in probes), previous.trial, ((line,), probes)
    for dish, family in (("鸡蛋汤", "汤"), ("小米粥", "粥")):
        story = f"昨晚我跟顾佳在青石桥吃了{dish}。"
        for verb in (
            "炖",
            "盛",
            "端",
            "煮",
            "熬",
            "做",
            "买",
            "卖",
            "打包",
            "加热",
            "倒掉",
            "烹制",
        ):
            for word in (dish, family):
                for i, text in enumerate(
                    (
                        f"那碗{word}是我跟谁一块儿{verb}的？",
                        f"我在青石桥和谁一起{verb}的{word}？",
                        f"谁陪我{verb}了{word}呀？",
                    )
                ):
                    probe = previous.Probe(text, "skip")
                    name = f"verb_{verb}_{word}_{i}"
                    yield "verb", name, (text,), previous.trial, ((story,), (probe,))


@torch.inference_mode()
def run(tag, reader_name):
    path = output(tag)
    files = (
        "trace_context_regression",
        "occasion_verify_transfer_audit",
        "occasion_verify_audit",
        "occasion_holdout",
    )
    stamp = report(reader_name, *files)
    parent = load(capacity=72, verify=True)
    candidate = TraceBank.from_bank(parent, reader=reader_name)
    counts = defaultdict(lambda: defaultdict(Counter))
    delta, wording = [], []
    for group, name, lines, evaluate, args in suite():
        # Only inject the public callback; all prompts, labels, polarity,
        # source checks and state transitions belong to the unchanged suites.
        before = evaluate(parent, *args)["rows"]
        with patch.object(previous, "hear", hear), patch.object(transfer, "hear", hear):
            after = evaluate(candidate, *args)["rows"]
        for line, old, new in zip(lines, before, after, strict=True):
            for version, row in (("parent", old), ("candidate", new)):
                counts[group][version].update(
                    n=1,
                    passed=int(row["correct"]),
                    writes=int(row["changed"]),
                    wrong=int(row["wrong_answer"]),
                    comparisons=int(row.get("comparison") is not None),
                    compared=int(row.get("comparison") is True),
                )
            if old != new:
                wording.append(
                    {"group": group, "id": name, "input": line, "parent": old, "candidate": new}
                )
            if old["correct"] != new["correct"] or old.get("comparison") != new.get("comparison"):
                delta.append(
                    {"group": group, "id": name, "input": line, "parent": old, "candidate": new}
                )
    if report(reader_name, *files) != stamp:
        raise ValueError("changed regression materials")
    save(
        path,
        {
            "provenance": stamp,
            "reader": reader_name,
            "reader_overlap_frozen": overlap(reader_name),
            "groups": counts,
            "changes": delta,
            "all_differences": wording,
            "scope": "Existing N1 web-diary diagnostic cases. The score functions and turn histories are unchanged. Previously seen material, not held out. The ledger intersection concerns the new trace-context worlds only.",
        },
    )
    for family, scores in counts.items():
        print(family, dict(scores), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--reader-name")
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
