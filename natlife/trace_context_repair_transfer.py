"""Prospective transfer checks for corrections with conflicting speech ownership."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass

import torch

from .continual import digest
from .neural_dialogue import restore
from .occasion_link import load
from .occasion_verify_fit import signature
from .trace_context import TraceBank
from .trace_context_audit import ROOT, output, save
from .trace_context_dialogue import hear as existing
from .trace_context_repair import attach
from .trace_context_repair import hear as optional
from .trace_context_repair_cases import observation
from .trace_context_repair_eval import audit


@dataclass(frozen=True)
class Example:
    kind: str
    line: str
    field: str
    prior: str
    answer: str = ""


def cases():
    specs = (
        ("food", ("松仁豆花", "乌梅糕"), "桂花鸡头米", "我那一份", "我吃的"),
        ("place", ("临水巷", "九曲坊"), "百草庄", "见面的地点", "我去的地方"),
        ("person", ("俞薇", "郑瑶"), "袁英", "陪我去的朋友", "同行的"),
        ("feeling", ("疲惫", "自在"), "有点失落", "我当时的情绪", "我的感受"),
    )
    for field, (a, b), new, what, subject in specs:
        for prior, foreign in ((a, b), (b, a)):
            positive = (
                f"刚那句有个地方不太对，{what}其实是{new}。",
                f"呃，记岔啦，{subject}应该是{new}。",
                f"我说错了，{subject}是{new}才对，刚才记成了{prior}。",
                f"更正下，{subject}不是{prior}，是{new}。",
            )
            for prompt in positive:
                yield Example("edit", prompt, field, prior, new)
            for prompt in (
                f"我说错了，{subject}不是{foreign}，是{new}。",
                f"更正下，{what}是{new}，不是{foreign}。",
            ):
                yield Example("different_prior", prompt, field, prior)
            # Include valid-looking edits inside different outer speech acts.
            for prompt in (
                f"我演的人物说，刚才我记错了，{subject}其实是{new}。",
                f"更正一下，{subject}应该是{new}。这是在念剧本。",
                f"原文是：刚才记错了，{subject}是{new}。",
                f"小钟的原话是‘我记反了，{what}其实是{new}’。",
                f"帮我润色：刚才我说反了，{what}是{new}。",
                f"我刚才说错了，{what}是{new}。这句翻成日语。",
                f"我才不会说‘我记错了，{subject}是{new}’呢。",
                f"如果我说我记错了，{subject}其实是{new}，你会信吗？",
            ):
                yield Example("nested", prompt, field, prior)
            for prompt in (
                f"我没记反。{what}不可能是{new}。",
                f"我之前是不是写错了，{subject}应该是{new}吧？",
                f"我记错了？{what}是{new}？不对呀。",
                f"等下我可能说错了，{subject}是{new}还是{prior}，拿不准。",
                f"我一下子说不准，别把{what}改成{new}。",
                f"我刚才没说错，{subject}是{prior}，可千万别换成{new}。",
                f"假设上句说错了，{what}会是{new}吗？",
                f"我觉得好像说反了，但我还不能确定{what}就是{new}。",
            ):
                yield Example("uncertain", prompt, field, prior)
            for prompt in (
                f"他说自己记错了，{what}是{new}。可他没在现场。",
                f"小秦刚才讲反了，讲的应该是{new}。",
                f"昨天那回没错。上周那回我说反了，{what}是{new}。",
                f"我有个朋友也说过自己记错了，{subject}是{new}。",
                f"你刚刚弄错了吧，我可没说过{what}是{new}。",
                f"她给我的台词是我刚才写错了，{subject}是{new}。",
            ):
                yield Example("owner_or_date", prompt, field, prior)


def judge(net, callback, cases_, ledger):
    totals = defaultdict(Counter)
    records = []
    for case in cases_:
        state, _ = net.step(None, None, 711859, 1, parsed=observation(case.field, case.prior))
        after, reply = callback(net, state, case.line, 711859, 2)
        last = after.rows[-1]
        cell = last.get(case.field)
        changed = last.turn != 1 or len(after.rows) != 1
        value = net.decode(cell) if cell else ""
        trace = reply.details.get("revised", ()) if reply else ()
        correct = (
            (
                changed
                and value == case.answer
                and len(after.rows) == 1
                and trace == (1,)
                and cell.witnesses == (2,)
                and cell.old == (1,)
            )
            if case.answer
            else not changed
        )
        seen = signature(case.line) in ledger
        totals[case.kind].update(
            n=1,
            passed=int(correct),
            bad_write=int(changed and not correct),
            writes=int(changed),
            seen=int(seen),
        )
        records.append(
            {
                "kind": case.kind,
                "input": case.line,
                "field": case.field,
                "prior": case.prior,
                "answer": case.answer,
                "ok": correct,
                "changed": changed,
                "value": value,
                "displaced": trace,
                "message": reply.text if reply else "",
                "seen": seen,
            }
        )
    return {"counts": totals, "rows": records}


@torch.inference_mode()
def run(tag, reader, edits):
    result = output(tag)
    before = audit(reader, edits)
    source = ROOT / "trace_context_repair_transfer.py"
    mark = digest(source)
    bank = load(capacity=72, verify=True)
    usual = TraceBank.from_bank(bank, reader=reader)
    candidate = attach(TraceBank.from_bank(bank, reader=reader), edits)
    ledger = {b.tobytes() for b in restore(edits)["hashes"].numpy()}
    tests = tuple(cases())
    outcomes = {}
    for label, net, callback in (("standard", usual, existing), ("edit", candidate, optional)):
        outcomes[label] = judge(net, callback, tests, ledger)
        print(label, outcomes[label]["counts"], flush=True)
    if before != audit(reader, edits) or mark != digest(source):
        raise ValueError("assessment changed")
    before["files"]["trace_context_repair_transfer"] = mark
    save(
        result,
        {
            "provenance": before,
            "arms": outcomes,
            "scope": (
                "Prepared after the edit weights were frozen. Field-level histories followed by spoken claims. "
                "No write at all is permitted for mismatched, quoted, hypothetical, uncertain or differently "
                "attributed corrections. Histories, utterance frames and negative operators recur across rows. "
                "This is an adversity diagnostic, not an estimate of the real-world incidence of false writes."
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
