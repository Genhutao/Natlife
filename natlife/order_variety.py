"""Order-course intervention: cross the wording, problem and incidental context.

New operations are *not* introduced. The same held operation groups, reporting
criteria and negative training pool are shared with the reader baseline. No
inspection of scoring questions, their code, or their outcomes during fitting.
"""

from random import Random

from .order_course import corpus, describe, held, language
from .order_program import AFFINE, ORDERS, RANK, SCANS

FIELDS = (
    ("夜班", "每次记录的结余", "班次"),
    ("温室", "各时刻的测量值", "时刻"),
    ("马拉松", "每公里的相对用时", "公里"),
    ("城市图书馆", "每天的借还差额", "天"),
    ("深海勘探队", "传感器读数", "采样点"),
    ("软件项目", "每轮测试的得分", "轮"),
    ("公交系统", "每站的客流变化量", "站"),
    ("桌游比赛", "每手得分", "手"),
    ("商场的账单", "所有商品的利润", "件"),
    ("风场", "每小时记录的发电偏差", "小时"),
)

DECOR = (
    ("实现 solve。", "函数不打印，多次调用互不干扰。"),
    ("Python 3，按所述次序接受输入，", "单测只传参数，不要读文件。"),
    ("时限两秒，内存 256 MiB。", "数据规模最大 200000，尽量节约空间。"),
    ("用 python 编写接口，", "减少不必要的扫描。不要修改输入。"),
    ("需要处理一个规模较大的实例。", "长度最多为 10^5，元素为整数。"),
    ("", "请给出完整解法，包含时间复杂度分析。"),
    ("这道算法题要求优化实现。", "不能把所有候选都存下来。"),
    ("请替我实现一个函数。", "输入保证满足限制。注意边界、空输入和重复数据。"),
    ("", "时间上限 O(n log² n)，空间 O(n)。"),
    ("题意如下。", "不要调用第三方包。接口名 solve，参数按上述顺序提供。"),
    ("", "n≤100000，整数的绝对值至多为10的9次方。"),
    ("题目描述。", "解法需要能通过压力测试，不能枚举全部组合。"),
    ("", ""),
)


# This text describes the surface of the question and is independent of its
# family. In particular, none of it is an extra filter on the required output.
def decorate(q, rng):
    lead, tail = rng.choice(DECOR)
    if rng.random() < 0.35:
        tail = rng.choice(DECOR)[1] + tail
    if rng.random() < 0.3:
        lead += rng.choice(("任务：", "\n", "请仔细读题。", "题面是中文。"))
    return lead + q + tail


def compare(p, a, b, rng):
    if p.measure == "sum":
        value = rng.choice(
            ("该段的累计净值", "这一段各数加起来的结果", "片段总和", "这段时间的数值之和")
        )
    elif p.measure == "absolute":
        value = rng.choice(
            ("相差的绝对值", "数值差距（取绝对值）", "两次记录的绝对差", "abs(%s-%s)" % (a, b))
        )
    else:
        x, y = AFFINE[p.measure]
        l, r = (a, b) if x > 0 else (b, a)
        k, h = (abs(x), abs(y)) if x > 0 else (abs(y), abs(x))
        left = l if k == 1 else rng.choice((f"{l}的{k}倍", f"{k} * {l}"))
        right = r if h == 1 else rng.choice((f"{r}的{h}倍", f"{h} * {r}"))
        if p.where in ORDERS and x * y < 0 and rng.randrange(4) != 0:
            return direct(left, right, p.where, rng), True
        value = left + ("+" if x * y > 0 else " - ") + right
        if p.measure in ("rise", "fall", "add") and rng.randrange(2):
            value = rng.choice(
                {
                    "rise": ("从前到后的增量", "后来的记录减先前的记录", "后者减前者"),
                    "fall": ("前者减后者", "前面的数减去后面的数", "早先的读数减去后一个"),
                    "add": ("两项合计", "这两个数的和", "两次记录相加"),
                }[p.measure]
            )
    return value, False


def direct(a, b, op, rng):
    choice = rng.choice(
        {
            "positive": ("要超过{}", ">{}", "要比{}大", "严格高于{}"),
            "negative": ("必须低于{}", "<{}", "比{}小", "小于{}"),
            "nonnegative": ("不能低于{}", "≥{}", "至少是{}", "不小于{}"),
            "nonpositive": ("至多为{}", "≤{}", "不能超过{}", "小于等于{}"),
        }[op]
    )
    return a + choice.format(b)


def narrative(p, rng):
    site, subject, unit = rng.choice(FIELDS)
    name = rng.choice(("records", "x", "a", "P", "nums", "weights", "d", "levels", "history", "table"))
    if p.view in ("chain", "schedule") or p.measure in SCANS[1:]:
        return site + "里有一个统计问题。" + describe(p, rng)
    first, second = rng.choice((("i", "j"), ("i", "j"), ("l", "r"), ("u", "v")))
    early, late = rng.choice(
        ((f"{name}[{first}]", f"{name}[{second}]"), ("前一项", "后一项"), ("较早的值", "较晚的值"))
    )
    value, complete = compare(p, early, late, rng)
    lo, hi = rng.choice((("L", "R"), ("low", "high"), ("lower", "upper"), ("minVal", "maxVal")))
    k = rng.choice(("k", "T", "cut", "threshold", "limit", "target", "bound"))
    head = rng.choice(
        (
            f"在{site}，{subject}依次组成整数列表{name}",
            f"已知{name}存着{site}的{subject}（整数，按先后排列）",
            f"参数一是整数序列{name}，按顺序表示{subject}",
        )
    )
    head += {1: "。", 2: f"，第二个参数为整数{k}。", 3: f"，再给整数{lo}和{hi}，前者不大于后者。"}[
        p.arity
    ]
    if p.view == "pair":
        items = rng.choice(("配对", "下标对", "组合", "不同的二元组"))
        d = rng.choice((f"{second}-{first}", "间隔（下标之差）", "两个位置相距的步数"))
        head += rng.choice(
            (
                f"任挑两{unit}，位置{first}<{second}。",
                f"看两个位置，先后记成{first}和{second}，前者必须在左。",
                f"选取两项，编号满足0≤{first}<{second}<n。",
            )
        )
    else:
        items = rng.choice(("时间段", "片段", "连续段", "子数组"))
        d = rng.choice(("长度", f"包含的{unit}数", "段长"))
        head += rng.choice(
            (
                f"选连续的若干{unit}（至少一{unit}）。",
                "从中截取一段连续记录，不允许空段。",
                "考虑全部非空的连续子数组。",
            )
        )
    if p.reduce in RANK:
        direction = rng.choice(("高", "大")) if p.reduce == "large" else rng.choice(("低", "小"))
        return head + f"以{value}为分数，求第{k}{direction}的分数。相同分数重复计，名次一定有效。"
    if not complete:
        value += rng.choice(
            {
                "positive": ("大于0", "为正值", ">0"),
                "negative": ("小于0", "为负值", "<0"),
                "nonpositive": ("不为正", "至多是0", "≤0"),
                "nonnegative": ("不为负", "达到0或以上", "≥0"),
                "equal": (f"刚好为{k}", f"恰好等于{k}", f"=={k}"),
                "ge": (f"达到或超过{k}", f"不少于{k}", f">={k}"),
                "le": (f"不能高于{k}", f"最多{k}", f"≤{k}"),
                "above": (f"大于{k}", f"严格超过{k}", f">{k}"),
                "below": (f"严格小于{k}", f"比{k}还低", f"<{k}"),
                "between": (f"处于[{lo},{hi}]", f"在{lo}到{hi}范围内（包含两个端点）"),
                "inside": (f"处于开区间({lo},{hi})", f"严格高于{lo}且低于{hi}"),
                "right_closed": (f"处在({lo},{hi}]", f"大于{lo}且至多{hi}"),
                "left_closed": (f"处在[{lo},{hi})", f"至少为{lo}但未达到{hi}"),
            }[p.where]
        )
    goal = rng.choice(
        {
            "number": (f"这样的{items}一共有几个", f"求有效{items}的数量", f"统计合格{items}的个数"),
            "gap_total": (f"输出所有合格{items}的{d}之和", f"累计每个有效{items}的{d}，返回总数"),
            "longest": (f"能达到的最大{d}是多少", f"把达标{items}的{d}取最大值"),
            "shortest": (f"最小的{d}是多少", f"把达标{items}的{d}取最小值"),
        }[p.reduce]
    )
    body = rng.choice(
        (
            f"只保留满足{value}的情况。{goal}",
            f"{goal}？合格的条件是{value}",
            f"规定{value}才算达标。{goal}",
        )
    )
    if p.reduce in ("longest", "shortest"):
        body += rng.choice(
            ("。若找不到就返回", "。没有可选的，答", "。一个也不存在时输出", "。无解给出")
        ) + str(p.empty)
    if p.mod:
        body += rng.choice(("，最终结果对{}取余", "，返回值 MOD {}", "。输出模 {} 后的值")).format(p.mod)
    return head + body + "。"


def expand(noise, seed=681442):
    rng = Random(seed)
    train, dev = corpus()
    raw = dict(train)
    for q, p in train:
        val = decorate(q, rng)
        if raw.setdefault(val, p) != p:
            raise ValueError("irrelevant text collision")
    for plan in language():
        if held(plan):
            continue
        n = 8 if plan.view in ("pair", "span") and plan.measure not in SCANS[1:] else 55
        for _ in range(n):
            q = decorate(narrative(plan, rng), rng)
            if raw.setdefault(q, plan) != plan:
                raise ValueError(q)
    deny = sorted(set(noise) | {decorate(q, rng) for q in noise})
    coding = [(decorate(q, rng), p) for q, p in dev]
    varied = [(decorate(narrative(p, rng), rng), p) for _, p in dev]
    if set(raw) & (set(deny) | {q for q, _ in dev + coding + varied}):
        raise ValueError("split overlap")
    return list(raw.items()), deny, {"plain": dev, "decoration": coding, "narrative": varied}
