"""An auxiliary task gives credit to individual clues without a complete plan.

Pairs preserve the same irrelevant description while one relation changes.
They never provide Python, algorithm IDs, benchmark examples or expected values.
"""

from random import Random

from .order_course import GRADE, ORDER_TEXT, WORD, operator
from .order_program import AFFINE, ORDERS, Relation


def fragments(seed=97451):
    rng = Random(seed)
    rows = []
    for _ in range(122):
        name = rng.choice(("A", "b", "k", "value", "t", "requirement", "x", "n", "lower", "threshold"))
        first = rng.choice(
            (
                "记录中",
                "只有",
                "若",
                "在子数组中，",
                "我的要求是",
                "先取正数和，再要求",
                "i<j时，",
                "请计数。条件为",
                "任选两天，",
                "",
            )
        )
        last = rng.choice(
            (
                "才保留",
                "时取长度",
                "，否则不算",
                "。",
                "再累计总数",
                "且不能是空集合",
                "。传参按顺序。",
                "时加入结果",
            )
        )
        for op, texts in WORD.items():
            word = rng.choice(texts).format(u=name, v="upper")
            rows.append((first + word + last, dict(where=op)))
        for order, texts in ORDER_TEXT.items():
            rows.append((first + rng.choice(texts) + last, dict(where=order)))
        for factor in ("maximum", "minimum", "spread", "sum", "absolute", "add", "fall", "rise"):
            desc = rng.choice(GRADE[factor]).format(x="a[i]", y="a[j]")
            rows.append(
                (
                    first
                    + desc
                    + rng.choice(("的累积", "，再乘长度", "的连续区间", "为准", "作为分数。")),
                    dict(measure=factor),
                )
            )
    for _ in range(63):
        for key in AFFINE:
            op = rng.choice(ORDERS)
            v = rng.choice(("nums", "height", "h", "data", "q", "t", "a"))
            left, right = v + "[i]", v + "[j]"
            text = operator(Relation("pair", key, op, "number"), rng, left, right, "u", "v")
            rows.append((text, dict(measure=key, where=op)))
    # Cross-domain wording. Supervision stays local to the missing field.
    for _ in range(42):
        subject = rng.choice(
            ("温度", "收入", "房价", "销量", "工时", "里程", "分值", "身高", "海拔", "风速")
        )
        for goal, phrases in {
            "number": ("对数", "这样的下标有多少对", "有几段符合要求", "几个片段", "合格的组合数"),
            "weighted": ("按时长加权后求和", "乘上长度再相加", "按段长加权累加"),
            "gap_total": ("段长总和", "把天数加起来", "间隔的总和", "时间差累计"),
            "peak": ("最大的面积", "面积最大", "长度乘高度的最大值", "最大的长方形面积"),
            "total": ("把每段的结果都加起来", "求总和", "求各区间的得分之和"),
            "shortest": ("最短", "相隔最近", "最少几天", "最少连续多少项"),
            "longest": ("最长", "相距最远", "最多连续多少天", "最长有几项"),
            "ways": ("最优解有几个", "最优方案数", "有几种最好的选法", "最长的方案共有几种"),
            "small": ("升序第k", "从小到大", "第m小", "第k低的数"),
            "large": ("降序第k", "从大到小", "第m大", "排名第k高"),
        }.items():
            rows.append((subject + "记录，" + rng.choice(phrases), dict(reduce=goal)))
        for view, phrases in {
            "span": ("一连几天", "一段时间内", "若干连续的", "相邻的几次", "某一段的", "挨在一起的"),
            "pair": ("两天的", "下标i<j的", "任意取两个", "两次读数", "挑一对"),
            "chain": ("可以跳过若干", "保持先后顺序选一些", "删掉一些项后", "选出一条子序列"),
            "schedule": ("一组互不冲突的预约", "不得有时间重叠", "任务之间允许衔接", "选择相容区间"),
        }.items():
            rows.append((rng.choice(phrases) + subject, dict(view=view)))
        for measure, phrases in {
            "unit": ("尽量多选", "件数最多", "个数最多", "按长度衡量"),
            "width": ("总覆盖时间", "时长最长", "最长总工时"),
            "value": ("净收益最高", "权重最大", "总金额最高", "总和最大", "总报酬"),
            "minimum": ("能够容纳的高度", "最矮", "最低", "短板决定高度", "不超过任何一个高度"),
            "maximum": ("最高", "最长的一项", "最高峰"),
            "spread": ("最高与最低的差距", "高低之差", "最高减最低"),
            "absolute": ("两次变化的幅度", "两个值相差多少，不计正负"),
        }.items():
            rows.append((subject + "取" + rng.choice(phrases), dict(measure=measure)))
    return rows
