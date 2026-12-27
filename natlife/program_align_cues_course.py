"""New teaching descriptions and minimal pairs. No evaluation imports or labels.

Only the previously accepted training programs have targets. Every pair
changes one semantic decision with the rest of the wording held constant.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import product
from random import Random

from .program_actions_run import hashed
from .program_reason_course import held, plans, teaching_program
from .program_rephrase_course import END, KEEP, MAP, READ

# New expressions are training-only. They never enter the model at inference.
SOURCES = (
    ("xs 里的是整数，按下标先后读一遍", "把整数列表 xs 本身当作待处理的数据"),
    (
        "沿着整数数组 xs 滑动两个格子宽的窗口，记录右数减左数",
        "将 xs 里每个整数减去它前面的整数，首项跳过",
    ),
    (
        "从 xs 左端开始不断把整数加进来，每次都写下新合计",
        "对整数数组 xs，在每一格记下走到此处的前缀和",
    ),
    (
        "对整数 xs 逐个计次，遇到某个数就写下它目前为止的频数",
        "整数 xs 从头读，每次记当前数已经出现过几回，本次也算",
    ),
    (
        "把整数列表 xs 每个相邻二元组的两数加起来",
        "对整数 xs 从第二项起逐项算本项加前一项",
    ),
    (
        "从左向右读整数 xs，在每一步抄下到当时为止最大的那个数",
        "每次都记录整数列表 xs 自开头至当前的最大项",
    ),
    (
        "把整数矩阵 xs 按行拆开，每行内的数相加，保持行序",
        "按行读取二维整数表 xs，一行输出一个行总和",
    ),
    (
        "xs 给出若干整数闭区间，每对端点之间连同两端共有几个整数就记几",
        "对 xs 里面每个整数区间，用右端点减左端点再加一",
    ),
    (
        "xs 是文本，相同字符挨在一起就合成一组，逐组写下字符数",
        "字符串 xs 逐段扫描，字符变化时切开，各段分别数长度",
    ),
    (
        "对整数 xs 每个位置，记录以此结尾的最长严格递增子序列的长度，中途可以跳过元素",
        "按整数数组 xs 各位置，算以这里收尾最多能选多少个严格上升的数，允许跳选",
    ),
    (
        "xs 是编号从 0 起的有向图出边表，按编号记每个顶点收到的边数，目标编号都合法",
        "逐个统计非负编号的各个顶点有几条入边，xs 按从 0 开始的顶点顺序给出合法出邻接表",
    ),
    (
        "依次读整数列表 xs，记下当前下标减去上次同值的下标，初见填 0",
        "对 xs 中整数每次出现，量一下与前一次出现的下标距离，从未见过就记 0",
    ),
    (
        "xs 是整数列，逐项找左侧离它最近且严格大于它的元素，记录从 0 起的下标，无则 -1",
        "从整数数组 xs 的每个位置往左扫，写下第一个更大项的零基索引，没有就写 -1",
    ),
    (
        "xs 是从 0 编号的非空有向图出邻接表，按编号记录节点 0 到各点的最少边数，没路时记 -1",
        "在零基非空有向无权图 xs 的出边表上从顶点 0 出发，按编号取每点最短步数，走不到算 -1",
    ),
)
PREDICATES = (
    ("比 k 大或跟它相等", "没有落到 k 以下"),
    ("比 k 严格小", "连 k 都没到"),
    ("数值和 k 不一样", "排除恰好等于 k 的情形后剩下"),
    ("去掉正负号后的结果大于 k", "和原点相距严格超过 k"),
    ("除以二的余数和 k 的相同", "跟 k 要么都是奇数要么都是偶数"),
)
VALUES = (
    ("沿用选中的原数", "保持它原来的数值"),
    ("替换为这个数的平方", "拿这个数跟自己相乘"),
    ("改写为这个数的绝对值", "负数变成相反数，其他原样保留"),
    ("从中减去 k", "把它换成原来的值减 k"),
)
RESULTS = (
    ("把变换完的值相加，没有就返回 0", "输出处理后各项的总和，空列表算零"),
    ("取变换后最大的那一项，没有则返回零", "返回结果里的最大值，空了给 0"),
    ("取变换后最小的那一项，没有则返回零", "返回结果里的最小值，空了给 0"),
    ("按先后返回全部处理结果组成的列表", "保留先后次序和重复项，输出列表"),
    ("返回变换后不重复的值共有多少个", "看结果里有多少种不同的数，只返回种类数"),
)
FRAMES = (
    "函数 solve(xs,k) 的 k 是整数。{a}。其中{b}的才入选。逐个{c}，再{d}。",
    "要写 solve(xs,k)。我最终想要的是这样：{d}。中间数据怎么来？{a}。只要{b}的，入选后才{c}。k 是整数。",
    "请实现 solve(xs,k)，第二个参数是整数。先明确入选门槛，待选值应当{b}。待选值是这么来的：{a}。每个入选值都要{c}，完成后{d}。",
    "实现 solve(xs,k)。用户问怎么处理 xs，答：{a}。问全部都要吗，答：只留{b}的，k 为整数。问拿到这些值后呢，答：逐项{c}，最后{d}。",
    "请写 solve(xs,k)，其中 k 为整数。对入选的数据逐一{c}，再{d}。这里入选是指原数据满足这个条件：{b}。原数据的取得方法是先{a}。",
    "solve(xs,k) 接收 xs 和整数 k。{a}。我只关心{b}的那些。先选完，各自{c}，用这些结果来完成最后一步：{d}。",
)
TABLES = (SOURCES, PREDICATES, VALUES, RESULTS)
OLD = (READ, KEEP, MAP, END)


def pair_plan(pool, plan, axis, rng):
    others = [
        choice
        for choice in pool[axis, plan[:axis] + plan[axis + 1 :]]
        if choice != plan
    ]
    return rng.choice(others)


def pair_texts(left, right, axis, rng):
    if held(left) or held(right):
        raise ValueError("reserved training composition")
    if [i for i, (a, b) in enumerate(zip(left, right, strict=True)) if a != b] != [
        axis
    ]:
        raise ValueError("expected one changed factor")
    frame = rng.choice(FRAMES)
    words = []
    for i, (parts, old) in enumerate(zip(TABLES, OLD, strict=True)):
        options = parts if rng.random() < 0.70 else old
        words.append((options, rng.randrange(min(map(len, options)))))

    def render(plan):
        chunks = [table[j][k] for (table, k), j in zip(words, plan, strict=True)]
        return frame.format(**dict(zip("abcd", chunks, strict=True)))

    return render(left), render(right)


def teaching_pairs(seed, copies):
    if not 1 <= copies <= 24:
        raise ValueError("expected between 1 and 24 passes")
    rng = Random(seed)
    original = list(plans(False))
    valid = {x for x in product(*(range(len(t)) for t in TABLES)) if not held(x)}
    if len(original) != len(valid) or set(original) != valid:
        raise ValueError("factor space changed")
    pool = defaultdict(list)
    for plan in original:
        for i in range(4):
            pool[i, plan[:i] + plan[i + 1 :]].append(plan)
    examples = []
    balance = Counter()
    for copy in range(copies):
        for idx, plan in enumerate(original):
            axis = (idx + copy) % 4
            other = pair_plan(pool, plan, axis, rng)
            a, b = pair_texts(plan, other, axis, rng)
            if a == b:
                raise ValueError("no distinguishing phrase")
            examples.append((plan, other, a, b, axis))
            balance[axis] += 1
    sources = {p: teaching_program(p) for p in original}
    return (
        examples,
        sources,
        {
            "seed": seed,
            "copies": copies,
            "groups": len(original),
            "pairs": len(examples),
            "unique_texts": len({q for e in examples for q in e[2:4]}),
            "axes": [balance[i] for i in range(4)],
            "texts": hashed(examples),
            "programs": hashed(list(sources.values())),
        },
    )
