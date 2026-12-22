"""Separate synthetic trajectories. Only current messages enter the reader, never model answers."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from random import Random
from typing import NamedTuple

import torch

from .concept_train import ROOT
from .continual import digest
from .quantity_digits import spell
from .quantity_net import read
from .quantity_runtime import Quantities


class Check(NamedTuple):
    group: str
    messages: tuple
    expected: str
    sources: tuple
    kind: str = "exact"


def cases(seed=809, repeat=28):
    r = Random(seed)
    for _ in range(repeat):
        a, b, c = r.randint(31, 78), r.randint(3, 19), r.randint(21, 51)
        p, q = r.sample(("苏秋", "辛月", "宋书", "俞琦", "杨雯", "林枫", "高倩", "乔铭", "贾莹"), 2)
        unit, item = r.choice(
            [
                ("张", "年卡"),
                ("枚", "纪念章"),
                ("个", "螺帽"),
                ("本", "图册"),
                ("颗", "玛瑙"),
                ("支", "铅笔"),
                ("块", "月饼"),
            ]
        )
        thing = unit + item
        ask = f"{p}现在有几{thing}？只答数字。"
        first = f"{p}有{a}{thing}。"
        second = f"{q}有{c}{thing}。"
        transfer = f"{p}递给{q}{b}{thing}。"
        inverse = f"{q}从{p}那里借了{b}{thing}。"
        donate = f"{p}送给{q}{b}{thing}。"
        pronoun = f"那一批还剩几{unit}？只写数字就好。"
        yield Check(
            "add_story",
            (f"另算一题。抽屉里有{a}{thing}，又放进{b}{unit}。现在有多少{unit}？只答数字。",),
            str(a + b),
            (1,),
        )
        yield Check(
            "take_story",
            (f"{p}收到了{a}{thing}，之后送出了{b}{unit}。最后还剩几{unit}？只写结果。",),
            str(a - b),
            (1,),
        )
        yield Check("equation", (f"麻烦算一下{a}减去{b}，写成等式。",), f"{a}-{b}={a - b}", (1,))
        yield Check(
            "product",
            (f"一共有{a}包，每包装{b}{thing}，总计有多少{unit}？请只报数字。",),
            str(a * b),
            (1,),
        )
        yield Check(
            "divide",
            (f"{a * b}{thing}，平分给{b}位同学，每个人能拿几{unit}？只给一个数。",),
            str(a),
            (1,),
        )
        yield Check(
            "number_form", (f"{spell(a)}加{spell(b)}等于多少？请写中文数字。",), spell(a + b), (1,)
        )
        yield Check("sum_symbol", (f"{a}+{b}=? 只写数字",), str(a + b), (1,))
        yield Check("mul_symbol", (f"{a}×{b}等于几？仅给数字",), str(a * b), (1,))
        yield Check("pronoun", (first, pronoun), str(a), (1, 2))
        yield Check(
            "two_updates",
            (first, f"又添了{b}{unit}。", f"之后拿走了{c // 2}{unit}。", ask),
            str(a + b - c // 2),
            (1, 2, 3, 4),
        )
        yield Check("role_separation", (first, second, ask), str(a), (1, 3))
        yield Check(
            "transfer_credit",
            (first, second, donate, f"{q}还有几{thing}？直接写数字。"),
            str(c + b),
            (2, 3, 4),
        )
        yield Check("transfer_debit", (first, second, transfer, ask), str(a - b), (1, 3, 4))
        yield Check("inverse_transfer", (first, second, inverse, ask), str(a - b), (1, 3, 4))
        yield Check(
            "hypothesis_value",
            (first, f"如果又添了{b}{unit}，现在共有多少{unit}？只答数字。"),
            str(a + b),
            (1, 2),
        )
        yield Check(
            "hypothesis_read_only", (first, f"假如拿走{b}{unit}，就剩几{unit}？", ask), str(a), (1, 3)
        )
        yield Check("supersede", (first, f"重新数过，{p}现在有{c}{thing}。", ask), str(c), (2, 3))
        yield Check(
            "insufficient", (f"{p}有{a}{thing}，中途卖掉一些。还剩几{unit}？",), "unknown", (1,), "view"
        )
        yield Check(
            "negative_guard", (first, f"拿走{a + b}{unit}，还剩多少？"), "impossible", (1, 2), "view"
        )
        yield Check("division_zero", (f"{a}除以0等于几？",), "indeterminate", (1,), "view")
        yield Check("non_integral", (f"{a * b + 1}÷{b}是多少？",), "inexact", (1,), "view")
        constraint = r.choice(
            (
                "家里停水了，洗不了菜",
                "路很颠，瓶子怕碎",
                "我只能走小路，还带了猫",
                "我很怕高，上不了天桥",
                "箱子太大，公交车上放不下",
            )
        )
        yield Check(
            "topic_recall",
            (
                "我们去野外写生吧，你来帮我想想。",
                f"你前面说「坐地铁去」。不过{constraint}。那怎么办？",
                f"{a}加{b}是多少？",
                "说回前面的安排，我当时提了什么困难？",
            ),
            constraint,
            (2, 4),
            "contains",
        )
        yield Check(
            "unrelated_numbers", (first, f"上周我跑了{b}公里。", f"{c}+{b}是多少？", ask), str(a), (1, 4)
        )
    for sentence in (
        "你会画画吗？",
        "能重复你刚才那句话吗",
        "我爱上了一首老歌。",
        "你愿意当我的猫吗？",
        "我手上有个小伤口",
        "我准备骑车去图书馆，帮我出个主意吧。",
        "从今天开始叫我小一。",
        "你喜欢我吗？",
        "我想演个坏蛋。",
        "我今天只休息了三个小时，太累了。",
        "我有两个疑问，先说哪个？",
        "给我三个不太常见的比喻",
        "那你还记得我刚才说的吗？",
        "我在第六层，下楼来吧。",
        "为什么你一直说一样的话？",
        "请翻译成英语：我有十二只羊。",
        "明天下午3点05分找我",
        "你还需要几分钟？",
        "一共几个字？",
        "帮我复述“九加八”。",
        "我十岁的时候就搬家了。",
        "我明天要考两门，心里很慌。",
        "我的房间号是1135",
        "我爱吃柚子，一天能吃两个",
        "只答能或不能",
        "给我来一段不超过30字的台词。",
        "你猜一猜我有几只猫",
        "你知道我家有几个人吗？",
        "再过五分钟回来。",
        "3月9日是我的生日。",
    ):
        yield Check("unrelated", (sentence,), "", (), "pass")


def compare(check, output):
    if check.kind == "pass":
        return output is None
    if output is None or output.sources != check.sources:
        return False
    if check.kind == "view":
        return output.action == check.expected
    if check.kind == "contains":
        return check.expected in output.text
    return check.expected == output.text


def audit(name="n1_quantity", seed=809, repeat=28):
    torch.set_num_threads(1)
    engine = Quantities.load(name)
    checks = list(cases(seed, repeat))
    texts = list(dict.fromkeys(t for c in checks for t in c.messages))
    events = {}
    for i in range(0, len(texts), 32):
        batch = texts[i : i + 32]
        events.update(zip(batch, read(engine.reader, batch), strict=True))
    branches = ["full", "memory", "focus"]
    groups = defaultdict(lambda: {"n": 0, "full": 0, "memory": 0, "focus": 0, "examples": []})
    for row in checks:
        group = groups[row.group]
        group["n"] += 1
        for branch in branches:
            state = None
            for j, t in enumerate(row.messages, 1):
                state, output = engine.apply(state, events[t], j, 15, without=branch)
            valid = compare(row, output)
            group[branch] += int(valid)
            if branch == "full" and not valid and len(group["examples"]) < 2:
                group["examples"].append(
                    {
                        "case": row._asdict(),
                        "output": output.text if output else None,
                        "details": output.report() if output else None,
                        "events": [events[t] for t in row.messages],
                    }
                )
    rng = Random(seed + 1)
    math = defaultdict(int)
    for _ in range(500):
        x, y = rng.randint(0, 99999999), rng.randint(1, 99999999)
        for op, l, r, truth in [
            ("plus", x, y, x + y),
            ("minus", x, y, x - y),
            ("times", x, y, x * y),
            ("split", x * y, y, x),
        ]:
            math[op] += int(engine.machine.compute(op, l, r) == truth)
    report = {
        "name": name,
        "seed": seed,
        "repeat": repeat,
        "total": len(checks),
        "groups": groups,
        "correct": {k: sum(g[k] for g in groups.values()) for k in branches},
        "digit_generalization": {"n_per_operation": 500, "correct": math},
        "sources": {
            p.name: digest(p)
            for p in (
                Path(__file__),
                ROOT / "quantity_runtime.py",
                ROOT / "quantity_machine.py",
                ROOT / "quantity_net.py",
                ROOT / "adapters" / (name + ".pt"),
                ROOT / "adapters" / "n1_quantity_machine.pt",
            )
        },
    }
    dest = ROOT / "results" / f"quantity_audit_{name}_{seed}.json"
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    for k, v in groups.items():
        print(k, *(v[c] for c in ("n", *branches)))
    print(report["correct"], len(checks), math)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="n1_quantity")
    parser.add_argument("--seed", type=int, default=809)
    parser.add_argument("--repeat", type=int, default=28)
    audit(**vars(parser.parse_args()))
