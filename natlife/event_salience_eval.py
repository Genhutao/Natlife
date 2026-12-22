"""Blind retrieval audit. No answer model, external service, logs or user data."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random

import torch

from .event_salience import BUDGET, CHECKPOINT, MEMORY, EventSelector, _chunks, _text
from .synthetic_long import build


# These seeds are fixed independently of training. The development set is separate.
SEEDS = {"fresh": 951037, "rewrite": 951043, "interleaved": 951047}
OUTPUT = Path(__file__).resolve().parent / "results" / "event_salience.json"

# Reword all questions and both signal and background events. No training module
# imports this file. The row mapping stays the same even if the wording changes.
REWRITE = (
    ("如果我要取回", "我若是想拿回"),
    ("按最后确认的记录得去哪儿找", "照最后核实的消息，应去什么地方"),
    ("保管这件东西的人是谁", "谁在负责保管这件物品"),
    ("那人最先带着它去了什么地方", "这个人带它最先到的是哪里"),
    ("层层转述中，最后被描述为持有那个想法的人是谁？只给人名。", "这串转述里，那想法最初出自谁？只写名字。"),
    ("只说那个人原本相信", "我问的是此人原本以为"),
    ("在哪，别混入查证的结果", "在什么地方，先不管后来查出什么"),
    ("那实际核实的地点呢", "实际查证后确认在哪里"),
    ("最先把东西借出去的人是谁", "物品最先是从谁那里借出的"),
    ("真正借到它、又把它还回去的人是谁", "哪位实际借到了东西，后来又还了它"),
    ("最后提到的那次，到底是谁提出请求却没借成", "最后那次有人开口却没能借到，是谁"),
    ("假如雨天计划按原样执行", "要是照雨天的计划去办"),
    ("应该送到哪里", "会给送到哪儿"),
    ("放下假设，实际送到了哪", "先不说如果，实际送去了哪个地方"),
    ("天气改变之前最初寄放处在哪", "变天前它最初寄存的地方是哪里"),
    ("第一次真的挪动之后停在哪里", "头一次搬动之后，落脚点在哪里"),
    ("只按已经发生的变动，最后在哪儿", "只算确实发生过的移动，最后落在哪"),
    ("既然有人写错了，那条被作废的记录写的是哪个地点", "那条写错并被作废的记录，填的是什么地方"),
    ("收好后，我把", "我收拾完把"), ("后来把", "随后把"), ("现在就收在", "眼下放在"),
    ("顺手将", "顺便把"), ("装进", "装入"), ("被我放进了", "让我放进了"),
    ("负责保管", "负责照管"), ("交给了", "托给"), ("先由", "暂由"),
    ("带着这些东西先到了", "带上这批东西先去了"),
    ("最后核对，", "最后对过了，"), ("连同手上的行李都到了", "和随身行李一同到达了"),
    ("在便条上写道", "写了张字条说"), ("向我透露", "私下告诉我"),
    ("一直以为", "本来以为"), ("管理员亲自核查后更正，实物", "经管理员核查，现更正如下，"),
    ("一开始，", "最初那会儿，"), ("归还了", "还回了"), ("原主人亲手签收", "物主本人签收"),
    ("并非没有问过", "不是没问过"), ("只是始终没借到", "结果还是没借到手"),
    ("本来寄放在", "起先寄存在"), ("如果明天下雨", "要是明儿下雨"),
    ("这只是预案", "这仅是备选方案"), ("后来天气晴朗", "后来是个晴天"),
    ("并未执行雨天的计划", "雨天方案就没用上"), ("其实把", "实际上把"),
    ("第一次更新", "头一次变动"), ("从原处搬到了", "由原来的地方搬去了"),
    ("第二次确实搬动了", "第二回真的挪了"), ("改放到", "这次改放在"),
    ("随后确认笔误，划掉了这一条", "事后证实写错，这条已被划去"),
    ("看到了", "见到了"), ("布置下周的展览", "准备下星期的展览"),
    ("能不能用", "可不可以拿"), ("我跟", "我和"), ("当礼物", "当作礼物"),
    ("前天从", "前一阵从"), ("若有空", "有空的话"), ("打算带上", "准备带上"),
    ("没说过要把", "没有提过要将"), ("那边借走的", "那里借来的"),
    ("那组只整理了", "那一组仅整理了"), ("开放时间提前了", "开门时间提早了"),
    ("同一天下午", "当天下午"), ("有人误以为", "有人误认为"), ("说到", "谈及"),
)


def rewrite(s):
    for old, new in REWRITE:
        s = s.replace(old, new)
    return s


def _interleave(scene, other, rng):
    first, second = scene["lines"], other["lines"]
    slots = set(rng.sample(range(len(first) + len(second)), len(first)))
    rows = sorted(slots)
    a, b = iter(first), iter(second)
    lines = [next(a if i in slots else b) for i in range(len(first) + len(second))]
    return lines, rows


def _cases(mode, count, seed, *, transform=None):
    rng = random.Random(seed)
    for serial in range(count):
        s = build(serial, seed)
        lines = s["lines"]
        indices = range(len(lines))
        queries = [q["q"] for q in s["questions"]]
        if mode == "rewrite":
            lines = list(map(rewrite, lines))
            queries = list(map(rewrite, queries))
        elif mode == "interleaved":
            # Two equally valid unanchored questions would be inherently ambiguous.
            if s["kind"] not in ("revision", "route", "counterfactual"):
                continue
            lines, indices = _interleave(s, build(serial, seed + 1), rng)
        if transform is not None:
            lines, queries = transform(lines, queries)
        gold = [{indices[i] for i in q["sources"]} for q in s["questions"]]
        yield lines, queries, gold, s["kind"], s["level"]


def _accumulate(c, predicted, gold, lengths, total, memory):
    selected = set(predicted)
    c["turns"] += 1
    c["hits"] += int(gold <= selected)
    c["exact"] += int(gold == selected)
    c["required"] += len(gold)
    c["missed"] += len(gold - selected)
    c["distractors"] += len(selected - gold)
    c["selected"] += len(selected)
    c["lines"] += len(lengths)
    c["chars"] += total
    c["selected_chars"] += sum(lengths[i] for i in selected)
    if memory is not None:
        c["gate_missed"] += len(gold.difference(memory.indices))
        c["memory_lines"] += len(memory.indices)
        c["memory_chars"] += sum(map(len, memory.lines))


def _report(c):
    def ratio(a, b):
        return round(a / b, 6) if b else None

    return dict(
        c, full_coverage=ratio(c["hits"], c["turns"]),
        exact_set=ratio(c["exact"], c["turns"]),
        miss_rate=ratio(c["missed"], c["required"]),
        false_share=ratio(c["distractors"], c["selected"]),
        false_positive_rate=ratio(c["distractors"], c["lines"] - c["required"]),
        chars_removed=ratio(c["chars"] - c["selected_chars"], c["chars"]),
        lines_removed=ratio(c["lines"] - c["selected"], c["lines"]),
    )


def audit(picker, mode, count, seed, *, transform=None):
    baselines, groups = defaultdict(Counter), defaultdict(Counter)
    # Separately report the cost of filling the entire budget with the frozen ranker.
    fixed = type(picker)(picker.net, picker.common, threshold=0.0)
    scenes = 0
    for lines, qs, gold, family, level in _cases(mode, count, seed, transform=transform):
        scenes += 1
        memory = picker.remember(iter(lines))
        grams = [_chunks(_text(s), 2) for s in lines]
        lengths = list(map(len, lines))
        size = sum(lengths)
        asked = []
        for j, q in enumerate(qs):
            asked.append(q)
            answer = picker.recall(memory, asked)
            k = len(answer)
            active = set().union(*(_chunks(_text(s), 2) for s in asked))
            lexical = sorted(
                range(len(lines)), key=lambda i: (len(grams[i] & active), i), reverse=True
            )[:k]
            baselines_at_turn = {
                "learned": answer,
                "fixed_budget": fixed.recall(memory, asked, budget=BUDGET),
                "latest_only": picker.recall(memory, [q]),
                "recent_same_k": range(len(lines) - k, len(lines)),
                "bigram_same_k": lexical,
            }
            for name, rows in baselines_at_turn.items():
                sketch = memory if name in ("learned", "latest_only", "fixed_budget") else None
                _accumulate(baselines[name], rows, gold[j], lengths, size, sketch)
            for key in (family, f"level_{level}", f"turn_{j+1}"):
                _accumulate(groups[key], answer, gold[j], lengths, size, memory)
    return dict(
        seed=seed, scenes=scenes, arms={k: _report(v) for k, v in baselines.items()},
        learned_groups={k: _report(v) for k, v in sorted(groups.items())},
    )


def run(*, count=200, development=False):
    if count < 25:
        raise ValueError("use at least one complete cycle of 25 scenes")
    torch.set_num_threads(2)
    picker = EventSelector.load()
    sha = sha256(CHECKPOINT.read_bytes()).hexdigest()
    result = dict(
        checkpoint_sha256=sha, memory_cap=MEMORY, output_cap=BUDGET,
        threshold=picker.threshold, parameters=sum(p.numel() for p in picker.net.parameters()),
        units="Per-question micro totals, Unicode characters. Strict current-question source sets. No generated answers.",
    )
    for i, (mode, seed) in enumerate(SEEDS.items()):
        if development and mode == "rewrite":
            continue
        report = audit(picker, mode, count, 420163 + i * 13 if development else seed)
        result[mode] = report
        print(mode, report["arms"]["learned"], flush=True)
        if development:
            print("by family", {k: v["full_coverage"] for k, v in report["learned_groups"].items() if "_" not in k})
    if not development:
        assert sha == sha256(CHECKPOINT.read_bytes()).hexdigest()
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--development", action="store_true", help="other seeds, no report written")
    torch.set_num_interop_threads(1)
    run(**vars(parser.parse_args()))
