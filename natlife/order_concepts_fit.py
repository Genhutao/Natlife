"""Train a span reader exclusively from the course and the fitting partition.

Keep the original withheld operation combinations. In a matched support
exercise, an extra incompatible requirement turns an otherwise positive
question into a reject. This distinction is learned, never applied as a rule.
"""

from __future__ import annotations

import json
from random import Random

import torch

from .continual import digest
from .order_concepts import Decoder, canonical, learn
from .order_course import held, language, negatives
from .order_fit import ROOT, STORE, info, measure
from .order_fragments import fragments
from .order_program import AFFINE, ORDERS, RANK, SCANS
from .order_reader import Decoder as Previous
from .order_reader import surface
from .order_varied_fit import CHECKPOINT as BASELINE
from .order_variety import expand
from .program_actions_run import hashed, snapshot

CHECKPOINT = STORE / "ocstudy.pt"
REPORT = ROOT / "results" / "order_concepts_training.json"
FILES = ("order_variety.py", "order_varied_fit.py", "order_concepts.py", "order_concepts_fit.py")
SEED = 738247

# Programming constraints, independent of the kind of task being taught.
HEADS = (
    "实现 Python 函数 {signature}。",
    "请按顺序传参，写出 {signature}，不要读标准输入。",
    "函数原型为 {signature}。下标从 0 开始。",
    "给出 {signature} 的实现。请考虑大数据的情况。",
    "我想写个程序做如下统计。",
    "",
)
TAILS = (
    "数据最多有十万条，别用平方级枚举。",
    "输入仅包含整数，数值可能重复。",
    "希望用 O(n log n) 时间和 O(n) 空间完成。",
    "n 不超过 2×10^5，数值的绝对值至多为 10^9。",
    "要求返回一个整数，不要输出过程。",
    "数据按下标从 0 编号。请勿改写传入的参数。",
    "注意数值相同的不同位置仍须分别考虑。",
    "下标从零开始，元素值允许重复，长度至多十万。",
    "不必提供示例调用，请在函数里直接返回答案。",
    "数据范围为 n≤100000，要求总复杂度 O(n log n)。",
    "",
)
EXTRA = (
    "只允许使用原始下标为偶数的记录。",
    "统计前先删去原始下标为奇数的记录。",
    "把输入拆成不相交的两半，分别求解并返回两个答案之差。",
    "把每一项各复制两遍插在原处以后再求解。",
    "分别对前缀执行上述操作，按前缀长从小到大返回答案列表。",
    "只保留开头的一半记录再进行计算。",
    "每隔三个位置去掉一个元素再开始计算。",
    "把最终返回值的十进制表示倒过来作为答案。",
    "每次删除其中一项后重新计算，返回所得结果的最大值。",
    "计算结果要再加上输入序列的长度。",
)
# Novel formulations of modifications used only for synthetic transfer measurement.
CHECK_EXTRA = (
    "先去掉所有编号是二的倍数的项，其余按原顺序交给算法。",
    "把每条输入记录连续写两次，用这个新序列代替原序列。",
    "要给出每个非空前缀的答案，最终返回一个数组。",
    "求出结果后，还要加上记录总数才是最终答案。",
)
JOIN = ("补充要求：", "另外，", "需要注意，", "")


def scaled(text, magnitude, rng):
    if magnitude == 1:
        return text
    digit = rng.choice((str(magnitude), {2: "两", 3: "三"}[magnitude]))
    return rng.choice((
        f"{text}的{digit}倍", f"{digit}倍的{text}", f"{magnitude}×{text}", f"{text}*{magnitude}",
    ))


def condition(kind, u, v, rng):
    return rng.choice({
        "positive": ("严格为正", "大于0", "高于零", "> 0"),
        "negative": ("小于0", "是负的", "低于零", "<0"),
        "nonpositive": ("不为正数", "至多为零", "≤0", "小于或等于0"),
        "nonnegative": ("不能是负数", "大于或等于零", "≥0", "至少为0"),
        "equal": (f"恰好等于{u}", f"为{u}", f"等于{u}", f"=={u}"),
        "above": (f"严格超过{u}", f"大于{u}", f"比{u}多", f">{u}"),
        "below": (f"严格小于{u}", f"不到{u}", f"比{u}少", f"<{u}"),
        "le": (f"不多于{u}", f"最多为{u}", f"不超过{u}", f"≤{u}"),
        "ge": (f"不低于{u}", f"至少为{u}", f"达到{u}以上（含）", f"≥{u}"),
        "between": (f"介于{u}、{v}之间，含两端", f"属于[{u},{v}]", f"至少{u}且至多{v}"),
        "inside": (f"介于{u}、{v}之间，端点除外", f"属于({u},{v})", f"超过{u}但不到{v}"),
        "left_closed": (f"不低于{u}但低于{v}", f"属于[{u},{v})", f"从{u}到{v}，不含右端"),
        "right_closed": (f"高于{u}但不高于{v}", f"属于({u},{v}]", f"从{u}到{v}，不含左端"),
    }[kind])


def quantity(p, name, i, j, rng):
    """Render the operand order explicitly, including signed coefficients."""
    if p.view == "span":
        return rng.choice(("区间内元素的和", "各项之和", "段内所有值相加", "这一段的总量", "子段和")), False
    first, second = rng.choice((
        (f"{name}[{i}]", f"{name}[{j}]"),
        ("左边的数", "右边的数"),
        ("较早那次的数值", "较晚那次的数值"),
        ("前者", "后者"),
        ("前一个数", "后一个数"),
    ))
    if p.measure == "absolute":
        return rng.choice((
            f"|{first}-{second}|", f"abs({second}-{first})", "两个数相差的绝对值",
            "差的绝对值", "较大的数减较小的数", "两项之间的绝对差值",
        )), False
    a, b = AFFINE[p.measure]
    left = scaled(first, abs(a), rng)
    right = scaled(second, abs(b), rng)
    if a < 0:
        left, right = right, left
    if a * b > 0:
        return rng.choice((f"{left}+{right}", "这两项的和", "两个数相加", "二者的合计")), False
    if p.where in ORDERS and rng.randrange(4):
        op = rng.choice({
            "positive": (">", "严格大于", "超过", "必须高于"),
            "negative": ("<", "严格小于", "低于", "必须小于"),
            "nonnegative": ("≥", "不小于", "至少为", "不低于"),
            "nonpositive": ("≤", "不大于", "最多是", "不得超过"),
        }[p.where])
        return left + op + right, True
    if p.measure in ("rise", "fall") and rng.randrange(3) == 0:
        return rng.choice((
            f"{left}相对{right}的增量", f"{left}与{right}的差（按此顺序相减）",
        )), False
    return left + rng.choice(("减", "减去", " - ", "扣除")) + right, False


def selection(p, rng):
    if p.view == "schedule":
        scope = rng.choice((
            "每条记录是(起点,终点,报酬)，起点小于终点。挑选若干时间不重叠的项目",
            "各项均含开始时刻、结束时刻、收益，起止严格有序。选若干互不冲突的活动",
            "列表的元素形如[开始,结束,权值]，时长为正。挑选没有重叠的一批区间",
        ))
        constraint = rng.choice({
            "positive": ("两个时间段不能有公共端点", "前一个结束必须早于后一个开始", "相接也算冲突"),
            "nonnegative": ("端点相连也允许", "前一个结束不晚于后一个开始", "可以首尾相接"),
        }[p.where])
        metric = rng.choice({
            "unit": ("选中项数", "次数", "所选的数量"),
            "value": ("总报酬", "累计收益", "权值总和"),
            "width": ("总持续时间", "累计时长", "覆盖的总长度"),
        }[p.measure])
    else:
        scope = rng.choice((
            "从整数序列里可以删除任意若干项，保留的数顺序不变",
            "挑出一个子序列，可以不连续，但先后不能改变",
            "可跳过任意项，按原顺序选取一些整数",
        ))
        constraint = rng.choice({
            "positive": ("后一个必须大于前一个", "严格递增", "从左至右越来越大"),
            "negative": ("后一个必须小于前一个", "严格递减", "从左至右越来越小"),
            "nonnegative": ("后一项不得小于前一项", "单调非降", "允许相等的递增序列"),
            "nonpositive": ("后一个不能超过前一个", "单调非升", "允许相等的递减序列"),
        }[p.where])
        metric = rng.choice(("长度", "选取个数")) if p.measure == "unit" else rng.choice(("元素总和", "所选各项之和"))
    goal = rng.choice((f"求{metric}的最大值", f"{metric}最大能是多少"))
    if p.reduce == "ways":
        goal = rng.choice((f"有多少种选择能使{metric}最大", f"使{metric}最大的方案有几种"))
        goal += "，选中的下标集合不同就分别统计"
    return f"{scope}，要求{constraint}。可以什么也不选。{goal}。"


def statement(p, rng):
    a = rng.choice(("arr", "nums", "x", "A", "h", "scores", "series"))
    i, j = rng.choice((("i", "j"), ("l", "r"), ("p", "q"), ("s", "t")))
    u, v = rng.choice((("low", "high"), ("lo", "hi"), ("lower", "upper")))
    if p.arity == 2:
        u = rng.choice(("k", "K", "target", "limit", "bound"))
    args = (a, u, v)[:p.arity]
    head = rng.choice(HEADS).format(signature="solve(" + ", ".join(args) + ")")
    if p.view in ("chain", "schedule"):
        body = f"输入列表{a}。" + selection(p, rng)
    else:
        adjective = "非负整数" if p.reduce == "peak" else "整数"
        seq = adjective + rng.choice(("列表", "数组", "序列")) + a
        head += rng.choice(("依次传入", "给定", "输入为", "现有", "已知")) + seq
        head += {1: "。", 2: f"和整数{u}。", 3: f"和两个整数{u}、{v}（{u}≤{v}）。"}[p.arity]
        if p.view == "pair":
            scope = rng.choice((
                f"任选一对位置{i}<{j}，不要求相邻",
                f"取两个下标{i}和{j}，其中0≤{i}<{j}<n",
                f"对每一对下标({i},{j})，{i}在{j}之前",
                f"从中任取两项，记靠前的下标为{i}，靠后的为{j}",
            ))
            item = rng.choice(("位置对", "下标对", "数对", "配对"))
            distance = rng.choice((f"{j}-{i}", "下标差", "位置间距", "两个下标的距离", "相隔的步数"))
        else:
            scope = rng.choice(("枚举所有非空子数组", "任取一段连续的元素，至少取一个", "考察每个连续非空片段"))
            item = rng.choice(("段", "连续区间", "子数组", "片段"))
            distance = rng.choice(("长度", "区间长度", "所含元素的个数", "段长"))
        if p.measure in SCANS[1:]:
            grade = rng.choice({
                "minimum": ("段内的最低值", "最小的数", "这一段的最小元素"),
                "maximum": ("段内的最高值", "最大的数", "这一段的最大元素"),
                "spread": ("段内极差", "段内最大数减去最小数", "该段最大值和最小值的差"),
            }[p.measure])
            if p.reduce != "total":
                grade += rng.choice(("乘该段的长度", "与段长相乘", "乘以它所含的元素个数"))
            goal = "求所有段里最高的得分" if p.reduce == "peak" else "求所有段的得分总和"
            body = f"{scope}。用{grade}作为分数，{goal}。"
        else:
            value, complete = quantity(p, a, i, j, rng)
            if p.reduce in RANK:
                by = "小" if p.reduce == "small" else "大"
                body = f"{scope}，记下{value}。所有结果中排第{u}{by}的是多少？重复也算，名次有效。"
            else:
                if not complete:
                    value += condition(p.where, u, v, rng)
                goal = rng.choice({
                    "number": (f"有多少{item}", f"求{item}的总数", "有几种选法", "统计符合要求的个数"),
                    "longest": (
                        f"求最大的{distance}", f"{distance}最大是多少",
                        "取相隔最远的两个位置的间距" if p.view == "pair" else "最长的一段有几项",
                    ),
                    "shortest": (
                        f"求最小的{distance}", f"{distance}最小是多少",
                        "取相隔最近的两个位置的间距" if p.view == "pair" else "最短的一段有几项",
                    ),
                    "gap_total": (f"所有{item}的{distance}加起来是多少", f"求{distance}之和", f"将各个{item}的{distance}累加"),
                }[p.reduce])
                body = rng.choice((
                    f"{scope}。要求{value}。在满足条件的情形中，{goal}？",
                    f"{scope}，如果{value}就算有效。只看有效的{item}，{goal}？",
                    f"{scope}。{goal}？其中仅考虑{value}的情况。",
                ))
                if p.reduce in ("longest", "shortest") or rng.randrange(3) == 0:
                    body += rng.choice(("无解时返回", "若没有满足要求的就答", "若找不到则结果为", "没有时记为")) + str(p.empty) + "。"
    if p.mod:
        modulus = rng.choice(("1000000007", "10^9+7")) if p.mod == 1000000007 else str(p.mod)
        body += rng.choice((f"答案对 {modulus} 取余。", f"结果按 {modulus} 取模。", f"返回结果 % ({modulus})。"))
    return head + body + rng.choice(TAILS)


def contrast(question, rng, *, transfer=False):
    """Two otherwise identical contexts, only one changes the required computation."""
    join = rng.choice(JOIN)
    clean = rng.choice(TAILS[:-1])
    incompatible = rng.choice(CHECK_EXTRA if transfer else EXTRA)
    return question + join + clean, question + join + incompatible


def curriculum(course):
    rows, reject, dev = expand(negatives(course))
    rng = Random(SEED)
    fitted = dict(rows)
    denied = set(reject)
    exercises = {}
    for p in language():
        withheld = held(p)
        rare = p.view in ("chain", "schedule") or p.measure in SCANS[1:] or p.reduce in RANK
        repetitions = 5 if withheld else (45 if rare else 14)
        target = exercises if withheld else fitted
        for _ in range(repetitions):
            q = statement(p, rng)
            if target.setdefault(q, p) != p:
                raise ValueError("ambiguous statement")
    for q, p in list(fitted.items()):
        if rng.randrange(9) == 0:
            yes, no = contrast(q, rng)
            if fitted.setdefault(yes, p) != p:
                raise ValueError("ambiguous contrast")
            denied.add(no)
    pairs = [(*contrast(q, rng, transfer=True), p) for q, p in exercises.items()]
    dev["contrast"] = [(yes, p) for yes, _, p in pairs]
    outside = [no for _, no, _ in pairs]
    for normalize in (surface, canonical):
        seen = {normalize(q) for q in fitted} | {normalize(q) for q, _ in fragments()}
        other = {normalize(q) for q in denied}
        check = {normalize(q) for items in dev.values() for q, _ in items}
        unsupported = {normalize(q) for q in outside}
        if seen & other or check & unsupported or (seen | other) & (check | unsupported):
            raise ValueError("overlapping examples")
    if any(held(p) for p in set(fitted.values())) or any(
        not held(p) for examples in dev.values() for _, p in examples
    ):
        raise ValueError("operation leakage")
    return list(fitted.items()), sorted(denied), dev, outside


def description(upstream, train, deny, dev, outside):
    meta = info(upstream, train, deny)
    meta["files"].update({name: digest(ROOT / name) for name in FILES})
    meta.update(
        seed=SEED, combinations=len({p for _, p in train}),
        baseline=digest(BASELINE), contrast_negatives=hashed(outside),
        validation={k: hashed([(q, p.tokens()) for q, p in items]) for k, items in dev.items()},
    )
    return meta


def evaluate(reader, dev, outside):
    report = {k: measure(reader, examples) for k, examples in dev.items()}
    clean = reader.read([q for q, _ in dev["contrast"]])
    noisy = reader.read(outside)
    flags = [(a >= 0.5, b < 0.5) for (_, a, _), (_, b, _) in zip(clean, noisy, strict=True)]
    report["paired_support"] = dict(
        total=len(flags), accepted=sum(x for x, _ in flags), rejected=sum(y for _, y in flags),
        both=sum(x and y for x, y in flags),
    )
    return report


def fit():
    if CHECKPOINT.exists() or REPORT.exists():
        raise FileExistsError("existing concept experiment")
    _, course, upstream = snapshot()
    train, deny, dev, outside = curriculum(course)
    meta = description(upstream, train, deny, dev, outside)
    print("train", len(train), len(deny), meta["combinations"], flush=True)
    model, stats = learn(train, deny, fragments())
    report = dict(meta=meta, fit=stats, evaluation={})
    prior = torch.load(BASELINE, map_location="cpu", weights_only=True)["model"]
    for key, reader in (("previous", Previous(prior)), ("concepts", Decoder(model))):
        scores = evaluate(reader, dev, outside)
        print(key, [s.get("scores", s) for s in scores.values()], flush=True)
        report["evaluation"][key] = scores
    if meta != description(upstream, train, deny, dev, outside):
        raise ValueError("changed course assets")
    with CHECKPOINT.open("xb") as stream:
        torch.save(dict(model=model, report=report), stream)
    with REPORT.open("x", encoding="utf8") as stream:
        json.dump(dict(report, sha256=digest(CHECKPOINT)), stream, indent=2, ensure_ascii=False)
        stream.write("\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    fit()
