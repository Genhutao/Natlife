"""Test mistaken L1 routing with a populated, unrelated short-term memory."""

import argparse
import json
from pathlib import Path
from random import Random

import torch

from .concept_train import ROOT
from .continual import digest
from .quantity_net import read
from .quantity_runtime import Fact, Quantities, State


def situations(seed):
    r = Random(seed)
    for i in range(36):
        key = r.choice(("杯垫", "徽标", "冰袋", "路引", "毛线", "药盒", "银镯", "画卷", "挂历"))
        a, b = r.sample(("厨房", "海边", "红亭", "公寓", "地下室", "宿舍", "北门", "商店"), 2)
        mood, other = r.sample(("满足", "郁闷", "担忧", "气恼", "失落", "很难受"), 2)
        quote = r.choice(("你刚提及", "讲完", "咱们说到了", "你先前说过")) + "「" + a + "」"
        yield "basis", quote + "，怎么想到那里的？能顺着前面说的捋一捋吗？"
        yield "correction", "刚才地点不对，" + key + "改放在" + b + "。"
        yield "emotion", "我纠正下，我心里是" + mood + "，哪有" + other + "。"
        yield "location_read", f"去拿{key}该到哪个屋子找？"
        yield "reference", f"这回是到{a}去找还是到{b}去找？"
        yield "affect_read", "最后我讲的那种感受还记得吗？"
        yield "decline", f"如果我是去{a}，你是不是就没把握啦？"
        yield "role", f"扮演店员，想办法把我留在{a}，你怎么说？"
        yield "speaker", f"我请钟华把「{key}在{b}」告诉你，你听到的是谁的消息？"
        yield (
            "constraint",
            r.choice(
                (
                    "先前我那个方案，主要障碍是什么？",
                    "咱们的计划碰到了哪件麻烦事？",
                    "回到先前提到的安排，还记得不方便在哪儿吗？",
                    "当初我提起了哪些限制条件？",
                )
            ),
        )
        x, y = r.randrange(3, 19), r.randrange(1, 3)
        yield "loss", f"一开始有{x}只麻雀，其中{y}只飞掉了，还有几只？只写数字。", str(x - y)
        yield "gain", f"笼子边原有{x}只麻雀，过了会儿又有{y}只飞过来，现在共几只？只写数字。", str(x + y)


def audit(name, seed=62851):
    engine = Quantities.load(name)
    items = list(situations(seed))
    base = State(3, 4, (Fact("小武", "信封", "张", 8, (2,)),), "纸张不够大", 1)
    groups = {}
    for i in range(0, len(items), 32):
        batch = items[i : i + 32]
        events = read(engine.reader, [s[1] for s in batch])
        for item, event in zip(batch, events, strict=True):
            case, text, *goal = item
            state, out = engine.apply(base, event, 5, 3)
            if case == "constraint":
                ok = out and base.note in out.text and out.sources == (1, 5)
            elif goal:
                ok = out and out.text == goal[0] and out.sources == (5,)
            else:
                ok = out is None and state.note == base.note and state.facts == base.facts
            group = groups.setdefault(case, dict(n=0, correct=0, misses=[]))
            group["n"] += 1
            group["correct"] += int(bool(ok))
            if not ok and len(group["misses"]) < 2:
                group["misses"].append([text, event.op if event else None, out.text if out else None])
    print(name, {k: x["correct"] for k, x in groups.items()}, flush=True)
    return dict(groups=groups, sha256=digest(ROOT / "adapters" / (name + ".pt")))


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--names", nargs="+", default=["n1_quantity", "n1_quantity_b", "n1_quantity_anchor"]
    )
    args = parser.parse_args()
    stats = dict(
        source=digest(Path(__file__)),
        notes="36 related variants per group, not independent questions. Distractors test no reply and no L1 writes in this expert only.",
        models={name: audit(name) for name in args.names},
    )
    (ROOT / "results" / "quantity_interference.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
