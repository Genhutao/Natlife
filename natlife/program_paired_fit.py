"""Train text readers from isolated, balanced interventions with matched surroundings.

No evaluation imports. Preserve both original writers, including the alignment
inferred solely from the eleven elementary teaching programs.
"""

import json
from itertools import product
from random import Random
from time import monotonic

import torch

from .continual import digest
from .program_general import Generator
from .program_general_course import GOAL, GRAPH, IGNORE, SEED, WIDTHS
from .program_general_fit import MODEL as PARENT
from .program_general_fit import REPORT as PARENT_REPORT
from .program_general_fit import language, save_new, setup, sources, training_data
from .program_semantic_course import descriptions
from .program_semantic_fit import RESULTS, ROOT, STORE, check, stamped

MODEL = STORE / "program_paired_reader.pt"
REPORT = RESULTS / "program_paired_training.json"


def metadata():
    return {**sources(), "program_paired_fit.py": digest(ROOT / "program_paired_fit.py")}


def groups(r):
    p = lambda s: r.choice(s.split("|"))
    noun = p("权值|价格|费用|权重|代价|得分|收益|花费|原始边权|边的值|收益值|权|路费")
    x = p("路径|路程|走法|方案|路线|行程|旅行方案|解法|一条路|可行路径|通路")
    step = p("段|条边|步|条路|次移动|次经过的边|站|段路|次行走|次转移|个路段")
    graph = p("图|有向图|有向网络|城市路网|线路图|有向多重图|带权有向图|有向带权图|有向路网")
    frame = p(
        "每"
        + step
        + "的"
        + noun
        + "|所有边的"
        + noun
        + "|原始"
        + noun
        + "|各"
        + step
        + "的"
        + noun
        + "|边权|w|"
        + noun
    )
    g0 = p(
        "非负|全不为负|大于等于零|不小于零|为非负整数|至少是0|不是负数|均大于等于0|不会为负|不允许为负|只取非负数"
    )
    g1 = p(
        "可能为负|允许是负数|允许为负|任意整数|也可以小于零|可以是负的|允许负数|有正有负|不保证非负|可正可负|允许小于0|可能有负值|可以取负值"
    )
    decl = [
        p(
            "可能有环|允许成环|允许回路|允许环|可能存在有向环|可含环路|可有回路|可能存在环|不保证无环|有环"
        ),
        p(
            "无环|一定没有环|保证无环|保证有向无环|是一个DAG|不存在回路|是DAG|没有有向环|不会有环|不存在有向环|不会形成环路|没有回路|是有向无环的|不含环|为一张有向无环图"
        ),
    ]
    graph_pair = []
    for i in range(2):
        clauses = [graph + decl[i], frame + (g0, g1)[i]]
        r.shuffle(clauses)
        graph_pair.append(
            r.choice(("，".join(clauses), r.choice(GRAPH[i]), clauses[0], decl[i], frame + (g0, g1)[i]))
        )
    yield (0,), [(q, (j,)) for j, q in enumerate(graph_pair)]
    obj = []
    for j in range(2):
        adj = p(
            (
                "最低|最小|最少|越少越好|尽量小|尽可能低|最便宜|越低越好|小|尽可能少|最小化",
                "最高|最大|最多|越多越好|尽量大|尽可能高|越高越好|越大越好|大|尽可能多|最大化",
            )[j]
        )
        obj.append(
            (
                r.choice(
                    (
                        r.choice(GOAL[j]),
                        "要求" + noun + "合计" + adj,
                        "返回" + adj + "的总" + noun,
                        "让" + x + "的总和" + adj,
                        adj + "累计" + noun,
                        "选取和" + adj + "的" + x,
                    )
                ),
                (j,),
            )
        )
    yield (1,), obj
    discount = []
    for action, mode in ((0, 0), *product((1, 2), (0, 1))):
        _, d, _, _ = descriptions((0, action, mode, 0, 0), r, clauses=True)
        if action:
            amount = p(
                (
                    "最多|至多|上限为|不能超过|可用不超过|一共最多|未必用完，共有|用零到|允许用不多于",
                    "必须恰好|必须正好|需要正好|恰好|用满|刚好|一定要用完|必须全部用掉|必须使用|要用完|整整|不多不少",
                )[mode]
            )
            kind = p(
                (
                    "免除费用|免费|变为零|全免|免单|减到0|不再计费|改成0|费用归零|零费用|当作0|权值置零|免去本次费用|免票",
                    "半价|折半|五折|一半|打对折|减半|变为w//2|变为floor(w/2)|除以二向下取整|半数|减至一半并向下取整",
                )[action - 1]
            )
            limit = amount + "k" + p("张券|次|个机会|回|次优惠|次特权|张票")
            d = r.choice(
                (
                    d,
                    limit + "，每次" + kind,
                    "通过一" + step + "时可以" + kind + "，" + limit,
                    kind + "券" + limit,
                )
            )
        discount.append((d, (action, mode if action else IGNORE)))
    yield (2, 3), discount
    histories = []
    for j in range(5):
        _, _, v, _ = descriptions((0, 0, 0, j, 0), r, clauses=True)
        if j in (1, 2):
            side = ("偶", "奇")[j - 1]
            v = r.choice(
                (
                    v,
                    x + "长度为" + side + "数",
                    "经过的边数必须是" + side + "数",
                    "总段数为" + side + "数",
                    x + "由" + side + "数" + step + "组成",
                    "只允许走" + side + "数" + step,
                )
            )
        if j == 3:
            v = r.choice(
                (
                    v,
                    "不允许相邻两" + step + "的" + noun + "都是奇数",
                    "奇数边不能连续出现",
                    "不能连续经过两条奇权边",
                    "两段相邻的路不能同为奇数",
                    "禁止连续两" + step + "都是奇数",
                    "两条奇数边不得相邻",
                    "相邻不能全奇",
                )
            )
        if j == 4:
            v = r.choice(
                (
                    v,
                    "至少经过一条原权为零的边",
                    "途中必须含零权边",
                    "要求走过零费用的路",
                    "至少有一" + step + "的" + noun + "为0",
                    "原来的" + noun + "必须有一次为零",
                )
            )
        histories.append((v, (j,)))
    yield (4,), histories


def teaching(n=950):
    r = Random(SEED + 613)
    rows = []
    for _ in range(n):
        for axes, group in groups(r):
            # Random framing is exactly replicated for all siblings. No
            # example supplies simultaneous graph/coupon/history labels.
            prefix = r.choice(
                (
                    "",
                    "",
                    "给定",
                    "对于从s到t的路径，",
                    "实现函数，",
                    "题目说明，",
                    "已知",
                    "每段路都按原权值计算，",
                    "题设如下：",
                    "有向边允许重边，",
                )
            )
            suffix = r.choice(
                (
                    "",
                    "",
                    "。不可达返回-1。",
                    "。求解从起点到终点的路线。",
                    "，允许重边。",
                    "。输入含n个点和m条边。",
                    "，原权值为整数。",
                    "。每段都有费用。",
                    "。每一步都必须沿有向边走。",
                )
            )
            for q, values in group:
                fields = [IGNORE] * len(WIDTHS)
                for i, v in zip(axes, values, strict=True):
                    fields[i] = v
                rows.append((prefix + q + suffix, tuple(fields)))
    return rows


def fit():
    setup()
    check(not MODEL.exists() and not REPORT.exists(), "existing run")
    start = monotonic()
    old = json.loads(PARENT_REPORT.read_text(encoding="utf8"))
    check(sources() == old["source"] and digest(PARENT) == old["weights"], "parent changed")
    records, local, whole = training_data()
    check(stamped((records, local, whole)) == old["data"], "teaching data changed")
    rows = teaching()
    package = torch.load(PARENT, weights_only=True, map_location="cpu")
    package["local"], stats = language(rows, 256)
    for name in ("local", "suffix"):
        decoder = Generator(package, name)
        check(all(decoder.decode(f) == program for f, program in records), "wrong training reassembly")
    with MODEL.open("xb") as f:
        torch.save(package, f)
    info = dict(
        weights=digest(MODEL),
        parent=digest(PARENT),
        base_training=digest(PARENT_REPORT),
        source=metadata(),
        text=stamped(rows),
        stats=stats,
        programs=len(records),
        seconds=round(monotonic() - start, 2),
        writers="unchanged from parent",
    )
    print(save_new(REPORT, info), stats["rows"], stats["parameters"])


if __name__ == "__main__":
    fit()
