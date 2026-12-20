"""Held-out chronological probes with full expected outcomes and a deliberately missing clue."""

import json
from datetime import date, timedelta

import torch

from .concept_train import ROOT
from .continual import digest
from .trace_memory import Timeline, load_timeline

DAY = date(2028, 2, 28)

CASES = [
    (
        "similar_names",
        [(0, "今天中午我和江晚一起吃了南瓜粥。")],
        [
            (1, "昨天午饭和江南一起吃了啥？", None, None),
            (1, "昨天中午我和江晚一起吃了什么？", "南瓜粥", 1),
        ],
    ),
    (
        "correction",
        [
            (0, "我早餐吃了蛋挞。"),
            (1, "更正一下，昨天早餐我吃的是牛肉粉。"),
            (1, "明天早餐我想吃面包。"),
        ],
        [(1, "昨天早饭我吃了什么？", "牛肉粉", 2), (1, "今天早餐我吃了什么？", None, None)],
    ),
    (
        "cross_field",
        [
            (0, "我和时雨一起去了海洋馆。"),
            (0, "我和时雨一起坐轮渡去上班了。"),
            (0, "晚上我和时雨一起吃了番茄面。"),
        ],
        [
            (1, "昨天我和时雨一起去了哪儿？", "海洋馆", 1),
            (1, "昨天我和时雨一起怎么出行的？", "轮渡", 2),
            (1, "昨天晚餐我跟时雨一起吃了啥？", "番茄面", 3),
        ],
    ),
    (
        "change",
        [(0, "我觉得很焦虑。"), (1, "我有点高兴。"), (1, "刚才我有些失望。")],
        [(1, "昨天我的心情怎么样？", "焦虑", 1), (1, "今天我感觉如何？", "失望", 3)],
    ),
    (
        "insufficient",
        [(0, "我读了《故都的秋》。"), (2, "我想去散步。")],
        [(3, "昨天午饭我吃了什么？", None, None), (3, "3天前我看的书叫什么？", "故都的秋", 1)],
    ),
    (
        "cue",
        [(0, "午饭我跟阿枫一起吃了豆花。")],
        [
            (1, "昨天中午我吃了什么？", "豆花", 1),
            (24, "二十四天前午饭我吃了什么？", None, None),
            (24, "24天前午饭我和阿枫一起吃的啥？", "豆花", 1),
            (24, "24天前午饭我和阿铃一起吃了啥？", None, None),
            (33, "33天前午饭我跟阿枫一起吃的是什么？", None, None),
        ],
    ),
    (
        "impression",
        [(0, "这事我一直忘不了。那天晚餐我吃了炒米粉。")],
        [(24, "24天前晚餐我吃了什么？", "炒米粉", 1)],
    ),
    (
        "complex",
        [(0, "中午我吃了茄子，没吃牛排。"), (0, "我和同学说好去公园，结果下雨没去。")],
        [(1, "昨天中午我吃了什么？", "茄子", 1), (1, "昨天我去了哪里？", None, None)],
    ),
    (
        "unrelated",
        [(0, "你是谁呀？"), (0, "我想问，你是不是不开心？"), (0, "可以扮演一个小偷吗？")],
        [(1, "昨天我去了哪里？", None, None), (1, "昨天我的心情怎么样？", None, None)],
    ),
]


@torch.no_grad()
def run(name="n1_contrast"):
    torch.set_num_threads(2)
    m = load_timeline(name)
    report = dict(
        encoder=digest(ROOT / "adapters" / (name + ".pt")),
        retention=digest(ROOT / "adapters" / (m.retention_name + ".pt")),
        cases=[],
    )
    for kind, history, qs in CASES:
        live = Timeline(m)
        for t, text in history:
            live.record(text, DAY + timedelta(days=t))
        for age, q, target, source in qs:
            result = live.recall(q, DAY + timedelta(days=age))
            good = result["token"] == target and result["source"] == source
            report["cases"].append(
                dict(
                    kind=kind,
                    history=history,
                    elapsed_days=age,
                    question=q,
                    target=target,
                    source=source,
                    actual=result,
                    correct=good,
                )
            )
            if not good:
                print(kind, q, target, result)
    report["exact"] = sum(r["correct"] for r in report["cases"])
    report["n"] = len(report["cases"])
    print(name, report["exact"], report["n"])
    (ROOT / "results" / (name + "_audit.json")).write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8"
    )


if __name__ == "__main__":
    import sys

    run(*sys.argv[1:])
