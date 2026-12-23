"""Counterfactual readout of the lexical bank vs. the learned secondary cue.

Uses a fixed set of public regression prompts. Includes misses. Neither
model sees the answer when forming a probe, even in the swapped condition.
"""

import json

import torch

from .concept_train import ROOT
from .continual import digest
from .occasion_aspect import ASPECT
from .occasion_bank import OccasionBank
from .occasion_dialogue import hear
from .occasion_hint_precision import VERSION
from .occasion_pivot import Pivot

CASES = (
    ("meal", ("昨天我和晓露在杉木街吃了萝卜面。",), "我跟谁吃的面？", "晓露"),
    ("swap", ("昨天我和小江在杉木街吃了萝卜面。",), "我跟谁吃的面？", "小江"),
    ("reordered", ("昨天我和小江在杉木街吃了萝卜面。",), "面是谁跟我一起吃的？", "小江"),
    ("specific", ("昨天我和小江在杉木街吃了萝卜面。",), "我跟谁吃的鸡蛋面？", None),
    ("distinct", ("昨天我和小江在杉木街吃了萝卜面。",), "跟我吃面包的是谁？", None),
    (
        "conflict",
        ("昨天我和小江在杉木街吃了萝卜面。", "今天我跟秋秋在新街吃了炒面。"),
        "我跟谁吃的面？",
        None,
    ),
    (
        "day",
        ("昨天我和小江在杉木街吃了萝卜面。", "今天我跟秋秋在新街吃了炒面。"),
        "昨天我跟谁吃的面？",
        "小江",
    ),
    (
        "alternative",
        ("昨天我和小江在杉木街吃了萝卜面。", "今天我跟秋秋在新街吃了炒面。"),
        "我在新街跟谁吃了面？",
        "秋秋",
    ),
    ("song", ("我跟阿峰在湖边听了歌。",), "我在哪儿听的歌？", "湖边"),
    ("melody", ("我跟阿峰在湖边听了歌。",), "我在哪里听的音乐？", "湖边"),
    ("companion", ("我跟阿峰在湖边听了歌。",), "我跟谁听的音乐？", "阿峰"),
    ("verb", ("我跟阿峰在湖边听了歌。",), "我在哪儿唱歌？", None),
    ("latte", ("昨天我在安静街喝了拿铁。",), "我在哪里喝的咖啡啊", "安静街"),
    ("coffee", ("昨天我在安静街喝了拿铁。",), "我在哪喝了拿铁？", "安静街"),
    ("drink", ("昨天我在安静街喝了拿铁。",), "我在哪喝了奶茶？", None),
    ("book", ("我在云端书店看了书。",), "我在哪里读书？", "云端书店"),
)


def test(model, events, q, goal):
    s = None
    seen = []
    for n, text in enumerate((*events, q), 1):
        s, a = hear(model, s, text, 74650, n)
        seen.append(a.details["event"] if a else "skip")
    refs = a.sources if a else ()
    text = a.text if a else ""
    covered = all(z == "record" for z in seen[:-1])
    ok = (
        covered and bool(refs) and goal in text
        if goal
        else covered and not refs and seen[-1] in ("ambiguous", "missing", "unverified")
    )
    return dict(events=seen, output=text, refs=refs, correct=ok, probes=a.details["probes"] if a else [])


def run():
    torch.set_num_threads(1)
    path = ROOT / "results" / ("audit_" + VERSION + ".json")
    if path.exists():
        raise FileExistsError(path)
    bank = OccasionBank.load(ASPECT, hint_name=VERSION)
    concept = bank.hint
    bank.pivot = Pivot.load()
    details = []
    for label, events, q, goal in CASES:
        entry = dict(case=label, events=events, question=q, expected=goal)
        for name, mode in [("without", None), ("with", concept)]:
            bank.hint = mode
            entry[name] = test(bank, events, q, goal)
        details.append(entry)
        print(label, entry["without"]["correct"], entry["with"]["correct"], entry["with"]["output"])
    summary = {k: sum(z[k]["correct"] for z in details) for k in ("without", "with")}
    info = dict(
        cases=len(details),
        passed=summary,
        source=digest(ROOT / "occasion_hint_audit.py"),
        details=details,
    )
    path.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(summary)


if __name__ == "__main__":
    run()
