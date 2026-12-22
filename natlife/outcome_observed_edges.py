"""Ablate lexical shortcuts by resampling character ranges inside labeled spans.

The augmentation is label-preserving. Inner function words and ambiguous
prefixes/suffixes prevent a model from treating any one character as a
boundary. Includes competing uses of comparative conjunctions in descriptions.
"""

import argparse
from dataclasses import replace

from .outcome_course import pick
from .outcome_observed import account, activities, question
from .outcome_observed_scope import change, narrated
from .outcome_spans import ALPHABET, LEAD, noun
from .outcome_train import train
from .studio import OBJECTS, SCENES

VERBS = (
    "准备|复习|参加|组织|去|回|取|做|练|写|看|装|拼|制作|运输|送|照顾|清洁|收拾|整理|排练|"
    "练习|探索|学习|选购|试穿|试用|实验|展示|管理|使用|打扫|安装|配置|拆开|研究|重做|搭建|拼接|加工|布置|照料"
)
TOOLS = "拿|对照|用|跟|从|分|和|在|先|找|照着|选择|听|带着|换|按|试用|打开|改用|借助|检查"
OBJECT_NAMES = (
    "测试|初试|考试|复试|笔试|赛程|展会|新车|晚点|酸奶|点单机|西点|礼盒|报表|蛋挞|夹心饼|"
    "航模|盒饭|外卖|爱心卡|中心站|爱心包|图书角|雕塑|纸袋|电脑包|车票|海报|甜品|午餐|早饭|"
    "公寓|书包|大箱子|台灯|画笔|火车站|盘子|贺卡|气球|面粉|速记本|收据|食谱|放心菜|开心果|"
    "教学楼|开心农场|帐篷|芝士|功课|灯架|面包|展台|录音棚|键盘|杂志|一日游|记事本|衣柜|盆栽|粘土"
)
COMMON = (
    LEAD
    + ALPHABET
    + (
        "的是用试做先做想换去选来靠当试着和用准备了时来去选先跟从到把在我给会人干面里心力"
        "度作功后再为今天上后开始准备之前时一大时间小效果切忙帮头单和结果事模用工时路心情家人"
    )
)


def label(r, role):
    chance = r.random()
    if chance < 0.19:
        return noun(r)
    if chance < 0.42:
        return "".join(r.choices(COMMON, k=r.randint(2, 7)))
    place = r.choice(OBJECTS + SCENES) if r.random() < 0.52 else pick(r, OBJECT_NAMES)
    verb = pick(r, VERBS if role == 0 else TOOLS)
    if r.random() < 0.18:
        return verb + r.choice(COMMON) + place
    return verb + place


def refill(row, r):
    positions = [(row.spans[i], row.spans[i + 1], i) for i in (0, 2, 4) if row.spans[i]]
    fields = list(row.spans)
    prev = 0
    text = ""
    seen = set()
    for a, b, i in sorted(positions):
        text += row.text[prev : a - 1]
        word = label(r, i)
        while word in seen:
            word = label(r, i)
        seen.add(word)
        fields[i : i + 2] = (len(text) + 1, len(text) + len(word))
        text += word
        prev = b
    return replace(row, text=text + row.text[prev:], spans=tuple(fields))


def edges(r):
    if r.random() < 0.76:
        row = narrated(r)
        return refill(row, r) if any(row.spans) and r.random() < 0.73 else row
    c, a, b = activities(r)
    j, sign = r.randrange(4), r.randrange(2)
    if r.random() < 0.35:
        return refill(question(r, c, a, b, j), r)
    value = change(r, j, sign)
    if sign and j == 0:
        thing = pick(r, "毛病|故障|结果|难处|困难|成效|状况|效果|麻烦|问题")
        same = pick(r, "还是|仍是|依旧是|又是|仍然是|跟从前一样是")
        word = pick(
            r, "那回事|那样|老一套|原来的样子|以前那副样子|没多大变化|一样差|没有起色|没有改善"
        )
        value = thing + same + word
    if sign and j == 2:
        condition = pick(
            r,
            "手都举不起来了|两手酸得抬不高|脚都迈不开|胳膊伸不直|腿都迈不动|胳膊都动弹不了|手脚都使不上劲|小腿都挪不动了|两脚都提不起来了",
        )
        value = pick(r, "累到|累得连|累得我|累得|做完累得") + condition
    row = account(r, c, a, j, sign, value)
    return refill(row, r) if any(row.spans) else row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="n1_outcome_observed_edges")
    p.add_argument("--steps", type=int, default=2900)
    p.add_argument("--seed", type=int, default=953219)
    p.add_argument("--rate", type=float, default=0.00049)
    args = p.parse_args()
    train(
        args.name,
        args.steps,
        args.seed,
        32,
        args.rate,
        base="n1_outcome_observed_scope",
        course=edges,
        extra=(
            "outcome_refine.py",
            "outcome_spans.py",
            "outcome_indirect.py",
            "outcome_observed.py",
            "outcome_observed_scope.py",
            "outcome_observed_edges.py",
        ),
    )
