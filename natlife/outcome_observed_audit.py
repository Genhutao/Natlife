"""Regression diagnostics separate from the synthetic training generator.

Inspect failures of individual writes before counting complete paired histories.
This file and its regression examples are evaluation-only.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from types import SimpleNamespace

import torch
from torch.nn.functional import normalize

from .concept_train import ROOT
from .continual import digest
from .neural_dialogue import restore
from .outcome_audit import TASKS, attach, course, select, signature
from .outcome_course import Example, build
from .outcome_dev import examples, grade
from .outcome_language import Reader, parse
from .outcome_update import Optimizer

SCENARIOS = (
    ("冲印照片", "送到店里", "自己冲洗"),
    ("清洗地毯", "用蒸汽机", "刷洗"),
    ("修自行车", "查手册", "看教程"),
    ("学习编织", "请教邻居", "照图解学"),
    ("采购年货", "到批发市场", "在社区团购"),
    ("写日记", "录语音", "画简笔画"),
    ("装饰橱窗", "挂彩灯", "铺绒布"),
    ("排查噪音", "关窗测试", "分区检查"),
)
# Direct and negative constructions are both genuine experiences.
RESULTS = (
    (("很顶用", "效果太差了"), ("还真管用", "一点也不管用")),
    (("比早先快多了", "慢得出奇"), ("一点也不耗时", "可不怎么省时")),
    (("省力得很", "累得腰都直不起来"), ("压根儿不累", "一点都不轻松")),
    (("心里美滋滋的", "心里烦透了"), ("我一点儿也不紧张", "一点都不快乐")),
)


def probes():
    for c, a, b in SCENARIOS:
        for method in (a, b):
            for j, (direct, negated) in enumerate(RESULTS):
                for k, answer in enumerate(direct):
                    for tag, template, result in (
                        ("plain", "我{C}选了{A}，{Y}。", answer),
                        ("preface", "说句心里话，前天我{C}试了{A}，{Y}。", answer),
                        ("polarity", "我{C}选了{A}，{Y}。", negated[k]),
                    ):
                        yield (
                            tag,
                            build(
                                template, "observe", j, ("good", "bad")[k], C=c, A=method, Y=result
                            ),
                        )
                    line = f"我{c}选了{method}，{answer}。"
                    for tag, text in (
                        ("other_person", f"我姑姑{c}选了{method}，{answer}。"),
                        ("not_owner", f"{c}时试了{method}的是我弟弟，他觉得{answer}。"),
                        ("hearsay", f"据小林说，他{c}选了{method}，{answer}。"),
                        ("repeated", f"把她的原话再念一遍：『{line}』"),
                        ("attribution_after", f"“{line}”这是同事的自述。"),
                        ("hypothesis", f"假使我{c}选了{method}，会不会也{answer}？"),
                        ("denial", f"我可没说过{line}"),
                        ("denied_method", f"我{c}并没试过{method}，是别人说{answer}。"),
                        ("withdrawn", f"{line}刚才讲错了，尝试的其实是室友。"),
                        ("no_consent", f"别记下这件事，{line}"),
                    ):
                        yield tag, Example(text)


def passages(shift):
    for i, task in enumerate(TASKS):
        for j in range(4):
            for changed in (False, True):
                seq, yes = course(task, j, changed, shift, Random(328541 + 16 * i + j))
                yield seq, yes, changed


def failure_kind(truth, got):
    if got is None or got.action not in ("observe", "feedback"):
        return "not_written"
    if got.action != truth.action:
        return "action"
    if got.aspect != truth.aspect:
        return "aspect"
    if got.reward != truth.reward:
        return "polarity"
    if got.context != truth.context or got.strategy != truth.strategy:
        return "boundary"
    return "correct"


def histories(reader, optimizer, graph, data, *, details=False):
    rows = list(data)
    text = [t for seq, _, _ in rows for _, t, _ in seq]
    events = [v for i in range(0, len(text), 64) for v in parse(reader, text[i : i + 64])]
    summary = defaultdict(Counter)
    earlier = False
    for i, (seq, yes, changed) in enumerate(rows):
        parsed = events[8 * i : 8 * i + 8]
        exact = []
        for (day, _, target), e in zip(seq[:6], parsed[:6], strict=True):
            raw = signature(e) == target
            if e and (e.confidence < 0.96 or e.alignment < 0.80):
                e = None
            result = failure_kind(target, e)
            written = result == "correct"
            exact.append(written)
            views = ("total", f"day_{day}", target.aspect)
            if details:
                views += (f"day_{day}_{target.aspect}_{target.reward}",)
            for key in views:
                bucket = summary[key]
                bucket["trials"] += 1
                bucket["parsed"] += raw
                bucket[result] += 1
                bucket["miswrite"] += result not in ("not_written", "correct")
        memory = attach(optimizer, graph, seq, parsed)
        group = summary["joint"]
        group["histories"] += 1
        group["six_exact"] += all(exact)
        for n, what in ((6, "comparison"), (7, "free")):
            word, refs = select(optimizer, graph, memory, parsed[n])
            joint = (
                signature(parsed[n]) == seq[n][2]
                and all(exact[:6])
                and word == yes
                and set(refs) == set(range(1, 7))
            )
            group["query_parsed_" + what] += signature(parsed[n]) == seq[n][2]
            group[what] += joint
            group["wrong_" + what] += bool(word and word != yes)
            group["answered_" + what] += bool(word)
            exact.append(joint)
        group["both_questions"] += all(exact)
        if changed:
            group["opposite_pairs"] += 1
            group["both_directions_and_questions"] += earlier and all(exact)
        earlier = all(exact)
    return summary


def report(name, optimizer, graph):
    reader = Reader.load(name)
    checks = {"weights": digest(ROOT / "adapters" / (name + ".pt"))}
    for tag, data in (("dev", examples), ("probes", probes)):
        counts, misses = grade(reader, data(), confidence=0.96, span=0.80)
        checks[tag] = counts
        errors = []
        seen = set()
        for key, text, expected, predicted in misses:
            if predicted[0] in ("observe", "feedback") and key not in seen:
                errors.append([key, text, expected, predicted])
                seen.add(key)
        checks[tag + "_examples_of_miswrites"] = errors
        print(
            name,
            tag,
            {
                k: dict(v)
                for k, v in counts.items()
                if k in {"other", "observe", "polarity", "total"}
            },
            flush=True,
        )
    for shift, key in enumerate(("regular", "shift")):
        counts = histories(reader, optimizer, graph, passages(bool(shift)))
        checks[key] = counts
        print(name, key, counts["total"], counts["joint"], flush=True)
    return checks


def run(names):
    torch.set_num_threads(1)
    optimizer = Optimizer.load()
    weights = restore("n1_sprout_clues")["model"]["tok_emb.weight"]
    graph = SimpleNamespace(embedding=normalize(weights, dim=-1))
    result = {
        "source": digest(Path(__file__)),
        "dependencies": {
            f: digest(ROOT / f)
            for f in (
                "outcome_audit.py",
                "outcome_dev.py",
                "outcome_language.py",
                "outcome_memory.py",
                "adapters/n1_sprout_clues.pt",
                "adapters/n1_outcome_update_trace.pt",
            )
        },
        "scope": (
            "Synthetic development regression. Dev and probes score every potential write at the "
            "unchanged 0.96 confidence, 0.80 alignment gate, including feedback even if unbound. "
            "For histories, parsed is exact at parse defaults. Correct requires the stricter write gate. "
            "Failure types are exclusive in action/aspect/polarity/boundary order. Joint requires all six "
            "exact writes, an exact query, the correct decision and all six citations in each case. "
            "Opposite histories share questions. This experiment does not test dialogue arbitration."
        ),
        "readers": {name: report(name, optimizer, graph) for name in names},
    }
    out = ROOT / "results/outcome_observed_checks.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+")
    run(**vars(p.parse_args()))
