"""Independent stream reductions and local Chinese language contrasts.

No source program here computes a route, explores a graph or composes a
discount with a reducer. The reference stream code is read as syntax only.
"""

import random

from .program_shift_lessons import contrasts

SEED = 3724051
WIDTHS = (3, 2, 3, 2, 5, 4)
NULL = tuple(WIDTHS)


def streams():
    # In supervised *sequence* examples each input channel has a two-part
    # key. A second addition concatenates labels and must remain unchanged.
    for i, (a, b, c) in enumerate(
        (
            ("running", "sample", "result"),
            ("prior", "x", "post"),
            ("a", "b", "c"),
            ("before", "measurement", "after"),
            ("subtotal", "reading", "replacement"),
            ("p", "q", "z"),
        )
    ):
        forms = (
            f"{a} + {b}",
            f"{a} + ({b} if {b} >= 0 else -{b})",
            f"{a} + {b} * {b}",
            f"{a} if {a} >= {b} and {a} >= -{b} else ({b} if {b} >= 0 else -{b})",
        )
        for j, form in enumerate(forms):
            # Interleave the decoy before and after the numerical update.
            first = (
                "        channel = head + suffix"
                if i % 2
                else "        channel = head + suffix\n        day = month + date"
            )
            extra = "        stamp = sample_id + run_id"
            update = f"        {c} = {form}"
            store = f"        table[channel] = {c}"
            valid = f"        if {c} > limit:\n            alarms.append(channel)" if i % 3 else ""
            body = filter(
                None,
                [
                    first,
                    f"        {a} = table.get(channel, 0)",
                    extra if i % 2 else "",
                    update,
                    valid,
                    store,
                    extra if not i % 2 else "",
                    "        history[stamp] = channel",
                ],
            )
            script = "def fold(rows, limit, month, date):\n    table = {}\n    alarms = []\n    history = {}\n"
            script += (
                f"    for head, suffix, {b}, sample_id, run_id in rows:\n"
                + "\n".join(body)
                + "\n    return table, alarms, history"
            )
            yield i, j, script


def reductions(r):
    p = lambda spec: r.choice(spec.split("|"))
    item = p(
        "测量值|各项|样本|每项|所有数据|数值|读数|各个数|采样值|各次记录|记录值|观测量|输入项|每个值|各项分值|数字|数组元素|分数|实际值|每笔金额"
    )
    begin = p("||把|将|取|逐个取|拿到|给出|输入")
    end = p("||即为得分|作为评分|得到最终分|算成总分|得到结果|作为整体指标|作结果|就是评价标准")
    direct = p(
        "直接相加|按正负号求和|原样累加|代数和|的总和|加总|保留正负号相加|全部加起来|的算术和|逐项求和|照原值合计|直接求和"
    )
    magnitude = p(
        "的绝对值|的大小即绝对值|的模|与0的距离|到零点的距离|先取绝对值|先去掉符号|先去掉负号|先转成非负的幅值|先取模"
    )
    combine = p(
        "求和|相加|累加|取总和|之和|求总和|的和|加在一起|全部加起来|再求和|再相加|汇总求和|加起来|后求和|并相加"
    )
    energy = p(
        "各自平方|的平方|逐项平方|自乘|先平方|先乘以自己|的二次方|各自乘自身|逐个平方|分别平方|做平方"
    )
    worst = p(
        "只取最大值|再找最大值|的最大值|里选最高的一个|后取最大|取峰值|中最大的那个|里最大的数|的最大者|只保留最大的|的上界即最大值|再取最大值|找出最高值"
    )
    yield begin + item + direct + end
    yield r.choice(
        (
            begin + item + magnitude + combine + end,
            "累加" + item + "的绝对值",
            "求" + item + "的绝对值之和",
            "取所有幅值的总和",
        )
    )
    yield r.choice(
        (
            begin + item + energy + combine + end,
            "累加" + item + "的平方",
            "求" + item + "的平方和",
            "取平方和",
        )
    )
    yield r.choice(
        (
            begin + item + magnitude + worst + end,
            "找出" + item + "中的最大绝对值",
            "仅以最大幅值计分",
            "得分就是最大的绝对值",
            "取绝对值最大的一项的幅度",
        )
    )


def language(size=1450):
    r = random.Random(SEED)
    only_graph = [
        "编写函数solve(n, edges, s, t, k)",
        "每个顶点可以从0编号到n-1",
        "从s到t的路线",
        "边以三元组提供",
        "所有限制基于原始费用",
        "每经过一条边最多使用一个名额",
        "允许多重边",
        "不可达时输出-1",
        "求一条路线",
        "起点与终点允许重合",
        "取整全部按向下取整",
        "无解时返回-1",
        "一段最多改价一次",
        "可以有多个最优解",
        "空走法分值是0",
        "每次只允许用一张券",
        "指定起点和终点",
        "当不存在这样的走法返回负一",
        "向下舍入",
        "每条边最多使用一张优惠券",
        "s与t可以是同一结点",
        "路线是否可行只看原权",
        "先进行价格调整再计算各项",
        "默认各边付原价",
        "总数为n",
        "图由n个点和若干边构成",
    ]
    for _ in range(size):
        for axes, examples in contrasts(r):
            for text, labels in examples:
                y = list(NULL)
                for axis, label in zip(axes, labels, strict=True):
                    y[axis] = label
                yield text, tuple(y)
        for mode, text in enumerate(reductions(r)):
            yield text, (*NULL[:-1], mode)
        # Teach selection of the optimization direction independently of
        # the way one candidate is summarized.
        noun = r.choice(
            "分数|评分|该数值|最终结果|这项指标|评价值|综合得分|这个结果|最后的评分|最终分值|目标值|它|这个数|分值|结果".split(
                "|"
            )
        )
        for goal, choices in enumerate(
            (
                "越小越好|最小|最低|尽量压低|尽可能小|越低越优|少为佳|尽量小|取得最小值|尽量低",
                "越大越好|最大|最高|尽量抬高|尽可能大|越高越优|多为佳|尽量大|取得最大值|尽量高",
            )
        ):
            text = (
                r.choice(("选择使", "让", "使", "求", "我们希望", ""))
                + noun
                + r.choice(choices.split("|"))
            )
            yield text, (NULL[0], goal, *NULL[2:])
        yield r.choice(only_graph), NULL
        yield (
            r.choice(
                ("无优惠可用", "没有任何优惠券", "一律原价", "不许改价", "没有豁免", "禁止用券")
            ),
            (*NULL[:2], 0, *NULL[3:]),
        )
        yield (
            r.choice(
                ("路线没有额外限制", "路径长度完全自由", "不用记录经过的边", "不限制路线的形式")
            ),
            (*NULL[:4], 0, NULL[5]),
        )
