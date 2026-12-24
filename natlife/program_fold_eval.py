"""Application transfer after training. Only use as an evaluation module.

The judge enumerates short complete walks and sets of payments, never a table
of optimal partial costs. Long layered inputs have an analytical walk sequence.
"""

from itertools import combinations
from random import Random

from . import program_general_eval as dag
from . import program_shift_eval as walk

# Four readings of each wording, one per reduction, in independently
# shuffled clause order. The same wording is used for both graph types.
CARDS = (
    (
        "尽力压低最后的评价值",
        "买单时让选中那段的价格变为零",
        "k张券可以不全花掉",
        "全程必须正好凑成偶数段",
    ),
    ("希望最终分值越低越好", "有券的那段费用减半向下取整", "需要恰好用掉k张券", "要走奇数条边"),
    (
        "让综合分数越大越好",
        "使用时免除当前这条边的全部费用",
        "手里的k次机会都得用完",
        "原权为奇数的两段不能紧挨着",
    ),
    (
        "要求结果达到最大",
        "用券那次只记原价的一半，向下取整",
        "有k张券，没有花完也行",
        "至少有一条边本身就标价为零",
    ),
    (
        "我要尽可能小的评分",
        "用一张抵扣券将该段收费改为0",
        "必须耗尽所给的k张券",
        "要经过至少一段原本就是0元的路",
    ),
    (
        "给我最低的最终分值",
        "凭券减价至原来的一半并向下取整",
        "用券总数不能大于k",
        "不允许连续走两条原始权值为奇数的边",
    ),
    ("最终评价越高越好", "可凭券把本次花费直接免掉", "可选不超过k次", "路线段数为奇数才算"),
    (
        "我们追求最高的评分",
        "券把这一段的金额除以二向下取整",
        "总共要使用正好k次",
        "边的总条数必须是偶数",
    ),
)
LABELS = (
    (0, 1, 0, 1),
    (0, 2, 1, 2),
    (1, 1, 1, 3),
    (1, 2, 0, 4),
    (0, 1, 1, 4),
    (0, 2, 0, 3),
    (1, 1, 0, 2),
    (1, 2, 1, 1),
)
GRAPH = (
    "有向图保证没有任何环，边的权值可能为负。",
    "允许有向环和负权，可以重复走，终点也能离开再回去，全程最多走n-1条边。",
)
FRAME = (
    "实现solve(n,edges,s,t,k)，在编号0到n-1的点中从s走到t。edges中的(u,v,w)表示u至v的整数费用w，允许平行边。"
    "每走一段至多可对该次费用用一张券，否则照原值收取。选路限制检查改价前的权值。"
    "分数使用改价后的序列，空序列记0，若无可行走法则返回-1。"
)
MEASURES = (
    (
        "各次实付保留正负后逐笔相加",
        "把每次结算数的绝对值相加",
        "每一次实付先各自平方后加总",
        "只用单次结算的最大绝对值作分数",
    ),
    (
        "以所有结算数的代数和作为分数",
        "把所有结算数去掉负号再求和",
        "实付的每一笔分别做平方再求和",
        "对实付逐个取绝对值再取最大值",
    ),
    (
        "对这一列原封不动求和",
        "数列的绝对值之和作结果",
        "这一列数的平方和作结果",
        "取这列数中最大的绝对值作结果",
    ),
    (
        "结算时直接累加每一项",
        "合计每笔实付到零点的距离",
        "将各次结算数逐个自乘再相加",
        "仅由绝对值最高的一笔决定分数，取其幅值",
    ),
)


def questions():
    for g, graph in enumerate(GRAPH, 1):
        for i, (fields, parts) in enumerate(zip(LABELS, CARDS, strict=True)):
            for j, operation in enumerate(MEASURES[i % len(MEASURES)]):
                clauses = [*parts, operation]
                Random(58160 + i).shuffle(clauses)
                yield (g, *fields, j), FRAME + graph + "；".join(clauses) + "。"


def reductions(items):
    return (
        sum(items),
        sum(map(abs, items)),
        sum(x * x for x in items),
        max(map(abs, items), default=0),
    )


def outcomes(fields, routes, k):
    maximum, coupon, exact, mode = fields
    possible = []
    for weights in routes:
        if not dag.legal(weights, mode):
            continue
        for count in range(k if exact else 0, min(k, len(weights)) + 1):
            for selected in combinations(range(len(weights)), count):
                paid = [
                    (w // 2 if coupon == 2 else 0) if i in selected else w
                    for i, w in enumerate(weights)
                ]
                possible.append(reductions(paid))
    result = tuple(map(max if maximum else min, zip(*possible))) if possible else (-1,) * 4
    if result[0] != dag.oracle((1, *fields), routes, k):
        raise ValueError("additive oracle disagreement")
    return result


def probes(graph):
    # Keep squared scores within exact integer range of browser serialization.
    for n, edges, s, t, k in dag.small_inputs() if graph == 1 else walk.inputs():
        edges = [[a, b, w if abs(w) < 10**6 else w // 10000] for a, b, w in edges]
        args = [n, edges, s, t, k]
        yield args, tuple(dag.paths(args) if graph == 1 else walk.enumerate_walks(args))
    # Negative odd edges distinguish the order of flooring and conversion
    # to magnitude. Parallel competing routes can prefer opposite objectives.
    for shift in (0, 1, 2):
        for cap in (0, 1, 2, 3):
            args = [
                7,
                [
                    [0, 1, -7 - shift],
                    [0, 2, 3],
                    [1, 4, 1],
                    [2, 4, 6],
                    [0, 3, -8],
                    [3, 5, 0],
                    [5, 4, 1 + shift],
                    [2, 5, -5],
                    [5, 4, 3],
                    [2, 4, 2],
                ],
                0,
                4,
                cap,
            ]
            yield args, tuple(dag.paths(args))
    for n in (35, 36):
        args, weights = dag.layered(n)
        args[-1] = 1
        yield args, (tuple(weights),)


def bank():
    result = {}
    for g in (1, 2):
        for args, routes in probes(g):
            for fields in LABELS:
                for j, value in enumerate(outcomes(fields, routes, args[-1])):
                    result.setdefault((g, *fields, j), []).append((args, value))
    vectors = {tuple(y for _, y in rows) for rows in result.values()}
    if len(vectors) != len(result):
        raise ValueError("indistinguishable task settings")
    return result
