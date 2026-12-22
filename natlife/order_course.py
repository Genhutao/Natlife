"""Factorized supervision for comparing, accumulating and ordering.

Only questions and typed operation IDs are used in the reader loss. The generator
is not consulted for decoding, confidence calibration or formal evaluation.
"""

from itertools import product

from .order_program import (
    AFFINE,
    BOUNDS,
    FOLDS,
    MODULI,
    ORDERS,
    RANK,
    SCANS,
    WEIGHTS,
    Relation,
)


def language():
    for view in ("chain", "schedule"):
        for measure in WEIGHTS[:2] if view == "chain" else WEIGHTS:
            for cond in ORDERS if view == "chain" else ("positive", "nonnegative"):
                yield Relation(view, measure, cond, "best")
                for mod in MODULI:
                    yield Relation(view, measure, cond, "ways", mod=mod)
    for measure, fold in product(SCANS[1:], ("total", "weighted", "peak")):
        if measure == "spread" and fold == "peak":
            continue
        for mod in MODULI if fold != "peak" else (0,):
            yield Relation("span", measure, "all", fold, mod=mod)
    for measure in (*AFFINE, "absolute", "sum"):
        view = "span" if measure == "sum" else "pair"
        for op in RANK:
            yield Relation(view, measure, "all", op)
        for cond, op in product(BOUNDS, FOLDS):
            if op in ("longest", "shortest"):
                for empty in (0, -1):
                    yield Relation(view, measure, cond, op, empty=empty)
            else:
                for mod in MODULI:
                    yield Relation(view, measure, cond, op, mod=mod)


# Semantically equivalent surfaces are sampled independently; no source
# programs, demonstration outputs, benchmark data or execution traces.
WORD = {
    "above": ("超过{u}", "严格大于{u}", ">{u}", "比{u}大", "高于{u}"),
    "below": ("未达{u}", "小于{u}", "<{u}", "比{u}小", "低于{u}"),
    "ge": ("不少于{u}", "至少{u}", "大于等于{u}", ">={u}", "不小于{u}", "达到{u}或更大", "下限为{u}"),
    "le": ("至多{u}", "小于等于{u}", "不超过{u}", "不大于{u}", "<={u}", "不能多于{u}"),
    "equal": ("恰等于{u}", "正好是{u}", "与{u}相同", "={u}", "为{u}"),
    "positive": ("是正数", "严格为正", ">0", "大于零"),
    "negative": ("是负数", "严格为负", "<0", "小于零"),
    "nonnegative": ("非负", ">=0", "不小于零", "至少是零"),
    "nonpositive": ("非正", "<=0", "不超过零", "至多是零"),
    "between": (
        "落在[{u},{v}]",
        "介于{u}和{v}之间，含端点",
        "在闭区间[{u},{v}]内",
        "从{u}到{v}，两端都算",
        "不小于{u}且不大于{v}",
    ),
    "inside": ("落在({u},{v})", "在开区间({u},{v})内", "介于{u}和{v}，不包括两端", "大于{u}且小于{v}"),
    "left_closed": ("在[{u},{v})之间", "左闭右开[{u},{v})", "至少{u}但小于{v}"),
    "right_closed": ("落在({u},{v}]", "左开右闭({u},{v}]", "大于{u}但不超过{v}"),
}
PAIRS = {
    "positive": (">", "大于", "超过", "比{}大"),
    "negative": ("<", "小于", "低于", "比{}小"),
    "nonpositive": ("<=", "不超过", "小于等于"),
    "nonnegative": (">=", "不少于", "大于等于"),
}
ORDER_TEXT = {
    "positive": ("严格递增", "严格上升", "每项比上一项大", "从小到大，不允许相等"),
    "negative": ("严格递减", "严格下降", "每项比上一项小", "从大到小，不能相等"),
    "nonnegative": ("非递减", "单调不降", "递增，可相等", "从小到大，允许相等", "每项都不小于上一个"),
    "nonpositive": (
        "非递增",
        "单调不升",
        "递减，可相等",
        "从大到小，相邻可以相等",
        "后一项不超过前一项",
    ),
}
GRADE = {
    "rise": ("{y}-{x}", "后一个值减去前一个值", "较晚值与较早值之差（后减前）"),
    "fall": ("{x}-{y}", "左项减右项", "前一项减去后一项"),
    "add": ("{x}+{y}", "二者之和", "两个值加起来", "这对数的和"),
    "absolute": ("|{x}-{y}|", "abs({y}-{x})", "两个数的绝对差", "二者差的绝对值", "两数在数轴上的距离"),
    "sum": (
        "元素总和",
        "区段中的和",
        "所有数之和",
        "区间和",
        "各项相加",
        "子数组的和",
        "这段的累计值",
        "总和",
    ),
    "maximum": ("最大值", "最大元素", "峰值", "区段中的最高值", "最大项"),
    "minimum": ("最小值", "最小元素", "最低点", "区间内的最小数", "最小项"),
    "spread": ("最大值与最小值之差", "极差", "最高值减最低值", "最大值减去最小值", "max - min"),
}


def coefficient(k, x, rng):
    if k == 1:
        return x
    return rng.choice((f"{k}*{x}", f"{k}{x}", f"{x}的{k}倍", f"{x}*{k}"))


def quantity(t, x, y, rng):
    if t in GRADE and (t not in AFFINE or rng.randrange(3)):
        return rng.choice(GRADE[t]).format(x=x, y=y)
    l, r = AFFINE[t]
    a, b = coefficient(abs(l), x, rng), coefficient(abs(r), y, rng)
    if l < 0:
        a, b = b, a
    sign = "+" if l * r > 0 else rng.choice(("-", "减去"))
    return a + sign + b


def operator(p, rng, x, y, u, v):
    if p.where in ORDERS and p.measure in AFFINE and sum(AFFINE[p.measure]) != 2 and rng.randrange(5):
        l, r = AFFINE[p.measure]
        a, b = coefficient(abs(l), x, rng), coefficient(abs(r), y, rng)
        if l < 0:
            a, b = b, a
        word = rng.choice(PAIRS[p.where])
        return a + (word.format(b) if "{}" in word else word + b)
    return quantity(p.measure, x, y, rng) + rng.choice(WORD[p.where]).format(u=u, v=v)


def order_story(p, rng, name):
    if p.view == "chain":
        constraint = rng.choice(ORDER_TEXT[p.where])
        subject = rng.choice(("子序列", "子序列（不必连续）", "按原顺序抽取的序列"))
        if p.measure == "unit":
            wanted = rng.choice(
                (
                    "最长" + constraint + subject,
                    "长度最大的" + constraint + subject,
                    constraint + "的最长" + subject,
                )
            )
            best = rng.choice(("长度", "元素个数", "项数"))
        else:
            wanted = rng.choice(("总和最高的", "元素和最大的", "总权重最大的")) + constraint + subject
            best = "总和"
        context = rng.choice((f"整数数组{name}", f"整数列表{name}", f"一排数{name}", f"序列{name}"))
    else:
        context = (
            rng.choice(
                (
                    f"任务表{name}，每条[l,r,w]含起止时间和报酬",
                    f"一批半开区间及其权值{name}，格式为(左端,右端,权值)",
                    f"预约列表{name}，每项给出开始、结束和收益",
                )
            )
            + "，开始小于结束。"
        )
        context += rng.choice(("不能重叠。", "不得冲突。", "只能选择互不相交的记录。"))
        context += (
            rng.choice(("严格分开，不能相接", "上次结束要早于下次开始", "端点相同算冲突"))
            if p.where == "positive"
            else rng.choice(("前后允许相接", "结束可以等于下一个的开始", "首尾衔接不算冲突"))
        )
        wanted, best = {
            "unit": ("任务数最多的安排", "任务数量"),
            "width": ("总时长最长的组合", "总时长"),
            "value": (
                rng.choice(("总收益最高的方案", "报酬总和最大的安排", "权值之和最大的计划")),
                "总收益",
            ),
        }[p.measure]
    if p.reduce == "best":
        text = rng.choice(
            (
                wanted + "的" + best,
                "最优" + best + "，目标是" + wanted,
                "能达到的最大" + best + "，选" + wanted,
            )
        )
    else:
        text = rng.choice(
            (wanted + "的个数", wanted + "有几种取法", wanted + "共有多少种", wanted + "的方案数")
        )
        text += rng.choice(("，按下标区分", "，位置不同算不同选择", "，选取下标不同就分别算"))
    return context + "。可不选。" + rng.choice(("求", "返回", "输出")) + text


def describe(p, rng):
    name = rng.choice(("a", "a", "b", "nums", "values", "S", "xs", "xs", "data", "v", "list0", "h"))
    noun = rng.choice(
        ("整数数组", "有正有负的数列", "数组", "一列整数", "整数列表", "长为n的数组", "读数", "整数序列")
    )
    prefix = rng.choice(("给定", "输入", "处理", "假设给你", "有", "现有", ""))
    if p.view in ("chain", "schedule"):
        result = order_story(p, rng, name)
    elif p.view == "span" and p.measure in SCANS[1:]:
        band = rng.choice(("连续段", "非空子数组", "非空连续区间", "连续子数组", "一段相邻元素", "子段"))
        value = rng.choice(GRADE[p.measure])
        scope = rng.choice(("每个", "每一个", "全部", "所有可能的")) + band
        ctx = noun + name
        if p.reduce == "peak":
            ctx = (
                rng.choice(("非负整数数列", "非负柱高列表", "高度均非负的长条列", "非负柱子高度")) + name
            )
            task = rng.choice(
                (
                    f"{value}乘段长，取所有结果中的最大值",
                    f"宽度和{value}的乘积，最大能是多少",
                    f"{value}乘以区间长度，求最大乘积",
                )
            )
        else:
            if p.reduce == "weighted":
                value += rng.choice(("再乘本段的长度", "与段长的乘积", "乘以区间宽度"))
            task = value + rng.choice(
                ("，最后累加所有结果", "，返回它们的总和", "，所有区间的结果之和是多少", "，再全部求和")
            )
        result = rng.choice(
            (
                f"{ctx}，对{scope}计算{task}",
                f"{ctx}。考虑{scope}，计算{task}",
                "给出" + ctx + "，取" + scope + "的" + task,
            )
        )
    else:
        u, v = (
            rng.choice((("l", "r"), ("lo", "hi"), ("x", "y"), ("lower", "upper"), ("L", "R")))
            if p.arity == 3
            else (rng.choice(("k", "m", "k", "limit", "b", "q", "target", "z")), "")
        )
        if name in (u, v):
            name = "arr"
        result = noun + name
        if p.arity == 2:
            result += rng.choice(("和整数", "，以及参数", "与", "，给一个整数")) + u
        elif p.arity == 3:
            result += rng.choice(("及上下限", "和边界", "，另有两个整数", "，再传入")) + u + "," + v
        x, y = f"{name}[i]", f"{name}[j]"
        if p.view == "pair":
            label = rng.choice(("下标对", "索引对", "位置对", "数对", "二元组"))
            each = rng.choice(("i<j", "i < j", "i在j左侧", "0<=i<j<n", "先选i再选更靠后的j"))
            distance = rng.choice(("下标间距", "j-i", "位置差", "两下标之间的距离"))
        else:
            label = rng.choice(
                (
                    "连续子数组",
                    "非空连续区间",
                    "连续段",
                    "非空子数组",
                    "子区间",
                    "连续片段",
                    "相邻的若干项",
                )
            )
            each = rng.choice(("长度非零", "至少含一项", "不允许空段", "不得为空", "非空"))
            distance = rng.choice(("长度", "段长", "元素个数"))
        if p.reduce in RANK:
            stat = quantity(p.measure, x, y, rng)
            sort = (
                rng.choice(("从小到大", "升序", "由小到大"))
                if p.reduce == "small"
                else rng.choice(("从大到小", "降序", "由大到小"))
            )
            digit = "小" if p.reduce == "small" else "大"
            action = rng.choice(
                (f"{sort}排序，取第{u}项", f"第{u}{digit}的值", f"按{sort}排列后返回排第{u}个的数")
            )
            task = f"考虑{each}的所有{label}。算{stat}，{action}，保留重复，保证名次合法"
        else:
            cond = operator(p, rng, x, y, u, v)
            if p.reduce == "number":
                task = rng.choice(
                    (
                        f"统计{each}且{cond}的{label}数",
                        f"有多少{label}满足{each}并且{cond}",
                        f"要求{each}，求{cond}的{label}个数",
                        f"求使{cond}的{label}总数，要求{each}",
                    )
                )
            elif p.reduce == "gap_total":
                task = rng.choice(
                    (
                        f"要求{each}，把{cond}的所有{label}的{distance}相加",
                        f"对符合{each}、{cond}的{label}返回{distance}之和",
                        f"{each}。若{cond}则累加其{distance}，输出总和",
                    )
                )
            else:
                d, g = ("短", "小") if p.reduce == "shortest" else ("长", "大")
                task = rng.choice(
                    (
                        f"求{cond}的最{d}{label}的{distance}，{each}",
                        f"满足{each}和{cond}，{distance}最{g}是多少",
                        f"返回使{cond}的{label}中最{g}的{distance}，{each}",
                        f"找出最{d}的{label}并返回{distance}。条件是{each}且{cond}",
                    )
                )
                task += rng.choice(
                    ("。找不到就输出", "。无解为", "，没有则为", "，不存在返回", "。没有符合条件的返回")
                ) + str(p.empty)
        result += rng.choice(("。", "，", "；")) + task
    if p.mod:
        result += rng.choice(
            ("。最后对{}取模", "，结果模{}", "，答案除以{}的余数", "。输出答案 % {}")
        ).format(p.mod)
    intro = rng.choice(
        (
            "",
            "求解如下问题。",
            "写函数 solve。",
            "用 Python 完成，返回整数。",
            "用 Python 3 编程。",
            "实现一个函数，参数按给出顺序。",
        )
    )
    return intro + prefix + result + "。"


def held(p):
    """Withhold entire predicate / operation combinations across paraphrases."""
    import hashlib

    def hashkey(parts):
        return int(hashlib.sha256(str(parts).encode()).hexdigest()[:8], 16)

    # Keep the modulus and empty value variants on the same side.
    if p.view in ("chain", "schedule"):
        return hashkey((p.view, p.measure, p.where, p.reduce)) % 6 == 2
    if p.measure in SCANS[1:]:
        # Keep at least one example of each primitive.
        return p.measure == "maximum" and p.reduce == "weighted"
    return hashkey((p.measure, p.where, p.reduce)) % 5 == 1


def corpus(seed=103771):
    from random import Random

    train, dev = {}, {}
    rng = Random(seed)
    for p in language():
        n = (
            85
            if p.view in ("chain", "schedule") or p.measure in SCANS[1:]
            else (40 if p.reduce in RANK else 9)
        )
        table = dev if held(p) else train
        for _ in range(n if table is train else min(n, 12)):
            question = describe(p, rng)
            if question in train or question in dev:
                if train.get(question, dev.get(question)) != p:
                    raise ValueError(("ambiguous", question))
            else:
                table[question] = p
    assert not train.keys() & dev.keys()
    return list(train.items()), list(dev.items())


def negatives(rows):
    """Incompatible type signatures or operations from the *fitting* partition."""
    prefixes = (
        "graph_",
        "network_",
        "seq_",
        "language_",
        "structured_",
        "dag_",
        "window_pivot",
        "window_prefix",
        "monotone_windows",
        "ancestor_lift",
        "alignment_cost",
        "dictionary_trie",
        "running_median",
        "palindrome_radius",
        "tree_reroot",
        "component_boundary",
        "color_deque",
        "constrained_permutations",
        "digit_frequency",
        "subset_zeta",
        "capacity_search",
    )
    return sorted({q for q, _, f in rows if f.startswith(prefixes)})
