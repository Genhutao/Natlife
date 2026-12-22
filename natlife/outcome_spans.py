"""Separate boundary cues from the spelling of the things they delimit."""

import argparse
from dataclasses import replace

from .outcome_course import Example, pick
from .outcome_language import decode
from .outcome_refine import example
from .studio import SPEAKERS

ALPHABET = "飞雁霞庭书首展影操场电室开湖工作班拆迁灯光春风春季明年早上夜晚通道楼下单元中转公园听课猫狗熊练习入门基础知识山花房屋拍照社区过河布展物品传递周末聚会站车名旧巷电脑定时复读集会整理写任务下水道记账消暑跑步考研花卉图纸速写投篮田野露营阅读烹调旅行打卡短途运送看海参观电影展览应用程序做题上班修车学棋游戏坐船火车飞机乘车长途出行课表切菜排练问候演讲主持现场动员讲座"
LEAD = "用选挑去走乘搭学练画做烤跑买骑听试开拿看备写跳学改坐玩穿搭收录玩背订排上去做用"


def noun(r):
    n = r.randint(2, 8)
    return r.choice(LEAD + ALPHABET) + "".join(
        r.choice(ALPHABET) if r.random() < 0.8 else chr(r.randint(0x4E00, 0x9FA0)) for _ in range(n - 1)
    )


def transform(e, r):
    spans = list(e.spans)
    if not any(spans):
        return e
    changes = []
    for j, (a, b) in enumerate(zip(spans[::2], spans[1::2], strict=True)):
        if a:
            changes.append((a, b, j))
    text = ""
    pos = 0
    for a, b, j in sorted(changes):
        text += e.text[pos : a - 1]
        old = e.text[a - 1 : b]
        label = old if r.random() < 0.28 else noun(r)
        spans[j * 2 : j * 2 + 2] = [len(text) + 1, len(text) + len(label)]
        text += label
        pos = b
    text += e.text[pos:]
    if e.action in ("observe", "feedback"):
        text = text.rstrip("。，！？")
        text += pick(
            r,
            "|呢|呀|得多|多了|得很|得不得了|极了|得要命|到不行|太多了|了|得很呢|一些|得夸张|得吓人|得我受不了|啊|。",
        )
    return replace(e, text=text, spans=tuple(spans))


def diversify(r):
    e = example(r)
    if r.random() < 0.22:
        return e
    e = transform(e, r)
    if e.action in ("observe", "compare", "recommend") and r.random() < 0.14:
        person = r.choice(SPEAKERS)
        c, a, b = decode(e.text, e.spans)
        other = pick(
            r,
            f"{person}在想|{person}准备|{person}在考虑|朋友在纠结|同桌提到自己|帮忙转告|他打算|{person}问我|给{person}出主意|听她说|{person}也在犹豫|她在想|我听人说",
        )
        return Example(
            other + e.text
            if not a or r.random() < 0.45
            else pick(
                r,
                f"{other}{c}，试了{a}，听说很快|{person}在纠结{c}用{a}还是{b or noun(r)}，怎么选呢|{other}{c}该选{a}还是{b or noun(r)}，你说呢？|"
                f"我昨天{c}时选的不是{a}，最后用了{noun(r)}|我其实没有试过{a}来{c}|我没有说{c}的时候用{a}有效|我要{c}，从没用过{a}",
            )
        )
    return e


if __name__ == "__main__":
    from .outcome_dev import run
    from .outcome_train import train

    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="n1_outcome_spans")
    parser.add_argument("--steps", type=int, default=3200)
    args = parser.parse_args()
    train(
        args.name,
        args.steps,
        78697,
        32,
        0.00091,
        base="n1_outcome_scope",
        course=diversify,
        extra=("outcome_spans.py", "outcome_refine.py"),
    )
    run(args.name)
