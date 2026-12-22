"""Independent, synthetic trajectory checks for quantity adapters.

No lesson generator is imported. Score each intermediate reply, all factual
keys and values, source turns, and preservation of an unrelated L1 record.
"""

import argparse
import json
from pathlib import Path
from random import Random
from typing import NamedTuple

import torch

from .concept_train import ROOT
from .continual import digest
from .quantity_digits import spell
from .quantity_net import read
from .quantity_runtime import Fact, Quantities, State

BASE = State(9, 4, (Fact("霍老师", "铜锁", "把", 7, (2,)),), "当天买不到车票", 1)
SCENES = (
    ("栈桥边", "只", "红嘴鸥", "飞回来", "飞走"),
    ("石拱门旁", "辆", "越野车", "开过来", "开走"),
    ("荷叶下面", "条", "小泥鳅", "游过来", "游开"),
    ("紫藤架下", "只", "狸花猫", "跑回来", "跑远"),
    ("展馆里", "位", "参观者", "走进来", "走出去"),
    ("珊瑚礁附近", "艘", "考察船", "驶来", "驶离"),
    ("旧车站外", "名", "登山客", "赶来", "离开"),
    ("麦田边上", "只", "云雀", "飞来", "飞掉"),
)
NAMES = (
    "茹珺",
    "戴泽",
    "詹隽",
    "卢婉珂",
    "温砚青",
    "蒋榆",
    "禹畅",
    "芮桐",
    "狄蕴",
    "闻靖之",
)
GOODS = (
    ("枚", "珐琅扣"),
    ("张", "拓片"),
    ("块", "磁芯"),
    ("个", "陶哨"),
    ("颗", "橄榄核"),
    ("本", "剪谱"),
    ("支", "描线笔"),
    ("件", "护具"),
)


class Turn(NamedTuple):
    text: str
    facts: tuple = ()
    action: str = ""
    sources: tuple = ()
    answer: str = ""


def trials(seed=183407, repeat=40):
    r = Random(seed)
    for i in range(repeat):
        loc, u, item, enter, leave = SCENES[i % len(SCENES)]
        a, b, c = r.randint(17, 85), r.randint(2, 13), r.randint(3, 10)
        x = spell(a) if i % 3 == 1 else str(a)
        y = spell(b) if i % 3 == 2 else str(b)
        for direction, verb, n in (("gain", enter, a + b), ("loss", leave, a - b)):
            fact = ("", item, u, n, (5,))
            stem = f"{loc}原本有{x}{u}{item}"
            delta = f"不多久又有{y}{u}{verb}了"
            query = f"这地方现在有几{u}？只给数字。"
            yield (
                "place_" + direction,
                (Turn(f"{stem}。{delta}，{query}", (fact,), "value", (5,), str(n)),),
            )
            old = ("", item, u, a, (5,))
            updated = ("", item, u, n, (5, 7))
            yield (
                "resume_" + direction,
                (
                    Turn(stem + "。", (old,), "record", (5,)),
                    Turn("我昨晚只睡了五个小时，白天犯困。", (old,)),
                    Turn(delta + "。" + query, (updated,), "value", (5, 7), str(n)),
                ),
            )

        p, q = r.sample(NAMES, 2)
        unit, obj = GOODS[(i // len(SCENES) + i) % len(GOODS)]
        noun = unit + obj
        original = (p, obj, unit, a, (5,))
        added = (p, obj, unit, a + b, (5, 7))
        removed = (p, obj, unit, a + b - c, (5, 7, 8))
        first = Turn(f"{p}手里有{x}{noun}。", (original,), "record", (5,))
        ask = f"{p}手里还有几{noun}？请直接报数字。"
        yield (
            "novel_name_item",
            (first, Turn(ask, (original,), "value", (5, 6), str(a))),
        )
        yield (
            "two_changes",
            (
                first,
                Turn(
                    f"先问个别的，{b}+{c}等于几？只给数字。",
                    (original,),
                    "value",
                    (6,),
                    str(b + c),
                ),
                Turn(f"又买了{y}{unit}。", (added,), "record", (5, 7)),
                Turn(f"后来用掉了{c}{unit}。", (removed,), "record", (5, 7, 8)),
                Turn(ask, (removed,), "value", (5, 7, 8, 9), str(a + b - c)),
            ),
        )
        second = (q, obj, unit, c, (6,))
        balances = ((p, obj, unit, a - b, (5, 7)), (q, obj, unit, c + b, (6, 7)))
        for label, text, ids in (
            ("gift", f"{p}转交给{q}{y}{noun}。", (5, 6, 7)),
            ("borrow", f"{q}向{p}借了{y}{noun}。", (5, 6, 7)),
        ):
            yield (
                label,
                (
                    first,
                    Turn(f"{q}也有{c}{noun}。", (original, second), "record", (6,)),
                    Turn(text, balances, "transfer", ids),
                    Turn(ask, balances, "value", (5, 7, 8), str(a - b)),
                    Turn(
                        f"{q}如今有多少{noun}？只写数字。",
                        balances,
                        "value",
                        (6, 7, 9),
                        str(c + b),
                    ),
                ),
            )
        yield (
            "quoted",
            (Turn(f"帮忙把「{loc}有{a}{u}{item}，又有{b}{u}{enter}」翻译成法语。"),),
        )
        yield (
            "non_quantity",
            (
                Turn(
                    (
                        f"我爬了{a}级台阶就腿软，能陪我坐一会儿吗？",
                        f"把{obj}放去{b}号橱柜吧。",
                        f"请扮演一位摊主，说服{p}买{b}{noun}。",
                        f"{p}说她考了{a}分，觉得有点委屈。",
                        f"我约{q}在{b}点碰面，这话怎么用英语说？",
                    )[i % 5]
                ),
            ),
        )


def check(step, state, out):
    expected = {f[:3]: f[3:] for f in step.facts}
    expected.update({f.key: (f.value, f.origins) for f in BASE.facts})
    actual = {f.key: (f.value, f.origins) for f in state.facts}
    if (
        expected != actual
        or state.note != BASE.note
        or state.note_source != BASE.note_source
    ):
        return "memory"
    if not step.action:
        return "unwanted_reply" if out else ""
    if not out or out.action != step.action:
        return "action"
    if out.sources != step.sources:
        return "sources"
    if step.answer and out.text != step.answer:
        return "answer"
    return ""


def audit(name, rows):
    engine = Quantities.load(name)
    texts = list(dict.fromkeys(t.text for _, steps in rows for t in steps))
    events = {}
    for i in range(0, len(texts), 32):
        part = texts[i : i + 32]
        events.update(zip(part, read(engine.reader, part), strict=True))
    groups = {}
    for group, steps in rows:
        stats = groups.setdefault(
            group, {"n": 0, "correct": 0, "failures": {}, "examples": []}
        )
        stats["n"] += 1
        state = BASE
        for turn, step in enumerate(steps, 5):
            e = events[step.text]
            state, out = engine.apply(state, e, turn, BASE.day)
            error = check(step, state, out)
            if error:
                label = f"{turn - 4}_{error}"
                stats["failures"][label] = stats["failures"].get(label, 0) + 1
                if len(stats["examples"]) < 2:
                    stats["examples"].append(
                        {
                            "turn": turn,
                            "expected": step._asdict(),
                            "event": e,
                            "output": out.text if out else None,
                            "report": out.report() if out else None,
                            "facts": [f.__dict__ for f in state.facts],
                        }
                    )
                break
        else:
            stats["correct"] += 1
    print(name, {k: v["correct"] for k, v in groups.items()}, flush=True)
    return {
        "n": len(rows),
        "correct": sum(v["correct"] for v in groups.values()),
        "sha256": digest(ROOT / "adapters" / (name + ".pt")),
        "groups": groups,
    }


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--names", nargs="+", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--seed", type=int, default=183407)
    parser.add_argument("--repeat", type=int, default=40)
    args = parser.parse_args()
    if not args.tag.replace("_", "").isalnum():
        raise ValueError("invalid tag")
    dest = ROOT / "results" / f"quantity_holdout_{args.tag}.json"
    if dest.exists():
        raise FileExistsError(dest)
    rows = list(trials(args.seed, args.repeat))
    report = {
        "seed": args.seed,
        "repeat": args.repeat,
        "notes": "Ten related synthetic groups. Each step must match, including unchanged L1 on distractions. Failure labels use one-based step indices.",
        "sources": {
            p.name: digest(p)
            for p in (
                Path(__file__),
                ROOT / "quantity_digits.py",
                ROOT / "quantity_runtime.py",
                ROOT / "quantity_net.py",
                ROOT / "quantity_machine.py",
                ROOT / "adapters" / "n1_quantity_machine.pt",
            )
        },
        "models": {name: audit(name, rows) for name in args.names},
    }
    with dest.open("x", encoding="utf8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
