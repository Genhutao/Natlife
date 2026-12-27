"""Evaluation-only instruction views. The teaching code never imports this file.

Both views use the same 200 previously reserved combinations and the original
trusted examples. They measure additional language transfer, not unseen
algorithm invention. They are not independent of older evaluations at the
level of the underlying task or examples.
"""

from __future__ import annotations

from . import program_reason_composition as paired
from .order_concepts import canonical
from .program_binder import sentence
from .program_reason_course import plans

NAMES = ("linked", "corrected")
SOURCE = (
    "整数数组 xs 内的数，按原先顺序一项不落",
    "整数数组 xs 的相邻差，约定拿靠右的值减靠左的值",
    "整数数组 xs 从首项到当前位置的和，每个位置各写一条",
    "整数数组 xs 的元素出现时分别是这个值第几次露面，从一开始数",
    "整数数组 xs 内每一对前后紧挨着的数的总和",
    "整数数组 xs 截止每个位置见过的最高值，当前位置也算",
    "二维整数表 xs 的逐行合计，行的次序照旧",
    "xs 中每个闭区间覆盖几个整数，两头也算，端点都是整数",
    "文本 xs 里一个字符连续重复构成一段，各段分别有多少个字符，单个也算一段",
    "整数数组 xs 里以每一项收尾的严格上升子序列能达到的最大长度，允许跳项",
    "有向图 xs 各点入边条数，xs 是零基的出邻居表，按点号排列且编号合法",
    "整数数组 xs 每个数与前一次同值之间的下标差，头一次碰到写 0",
    "整数数组 xs 每个位置左手边与它最近且值严格更大的元素的零基下标，找不到写 -1",
    "从顶点 0 沿有向边最少走几步到每个点，xs 为从 0 编号的非空出邻接表，按点号排列，到不了填 -1",
)
KEEP = (
    "值可以等于 k，也可以大于 k",
    "数值必须落在 k 左边，不能碰到 k",
    "和 k 不相等就行",
    "到 0 的距离需要严格超过 k",
    "奇偶性得跟 k 对得上",
)
TRANSFORM = (
    "就用原数",
    "求它和它本身的乘积",
    "取与零的距离",
    "扣掉整数 k",
)
FINISH = (
    "把处理过的数全都加起来，没数可加就交回 0",
    "只交回处理后的最大值，空的时候用 0",
    "只交回处理后的最小值，空的时候用 0",
    "依次放进列表交回，顺序和重复项都保留",
    "交回处理后有几种不同的值",
)


def describe(plan, corrected):
    source, keep, transform, finish = plan
    premise = f"请写 solve(xs,k)，k 为整数。先顺次记下{SOURCE[source]}。"
    if corrected:
        mistaken = (transform + 1) % len(TRANSFORM)
        return (
            premise
            + f"之前说入选后要{TRANSFORM[mistaken]}，那句撤回。"
            + f"选取规则仍是{KEEP[keep]}。符合的每一项实际都要{TRANSFORM[transform]}。"
            + f"然后{FINISH[finish]}。"
        )
    return (
        premise
        + f"这些记录里，有一部分满足这个要求：{KEEP[keep]}。"
        + f"接下来只管这一部分。对它们逐项{TRANSFORM[transform]}，"
        + f"拿到这些新结果后，{FINISH[finish]}。"
    )


def questions(train):
    keys = list(plans(False, reserve=True))
    if len(set(keys)) != paired.PAIRS or len(keys) != paired.PAIRS:
        raise ValueError("paired split changed")
    questions = [describe(key, style) for style in (False, True) for key in keys]
    for normalize in (canonical, sentence):
        found = set(map(normalize, questions))
        if len(found) != 2 * paired.PAIRS or not found.isdisjoint(
            normalize(q) for q, _, _ in train
        ):
            raise ValueError("new view collision")
    return questions, keys


def metrics(rows):
    result = paired.metrics(rows)
    for old, fresh in zip(paired.GROUPS, NAMES, strict=True):
        result[fresh] = result.pop(old)
    pairs = result["paired"]
    pairs["linked_only"] = pairs.pop("course_only")
    pairs["corrected_only"] = pairs.pop("new_only")
    return result
