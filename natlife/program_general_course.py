"""Only the heap lessons carry state. DAG lessons have no path constraint.

The two algorithms deliberately agree on the local representation of a state,
a transition and a score. No lowering is defined for their held combinations.
"""

from random import Random

from .program_semantic_course import descriptions

AXES = ("acyclic_signed", "maximize", "coupon", "exact", "history")
WIDTHS = (2, 2, 3, 2, 5)
SEED = 857903
IGNORE = -100


def lessons():
    yield (0, 0, 0, 0, 0)
    for coupon in (1, 2):
        for exact in (0, 1):
            yield (0, 0, coupon, exact, 0)
    for history in (1, 2, 3, 4):
        yield (0, 0, 0, 0, history)
    for maximize in (0, 1):
        yield (1, maximize, 0, 0, 0)


def elementary(fields):
    if fields not in set(lessons()):
        raise ValueError("only elementary programs are available")
    dag, maximize, coupon, exact, history = fields
    op = ">" if maximize else "<"
    lines = ["def solve(n, edges, s, t, k):"]
    if dag:
        lines.append("    degree = [0] * n")
    else:
        lines.append("    from heapq import heappop, heappush")
    lines += [
        "    arcs = [[] for i in range(n)]",
        "    for a, b, w in edges:",
        "        arcs[a].append((b, w))",
    ]
    if dag:
        lines.append("        degree[b] += 1")
    lines += [
        "    counter = (0,)" if coupon else "    counter = ()",
        "    memory = (0,)" if history else "    memory = ()",
        "    start = counter + memory",
        "    scores = [{} for i in range(n)]",
        "    scores[s][start] = 0",
    ]
    if dag:
        lines += [
            "    best = None",
            "    ready = [i for i in range(n) if not degree[i]]",
            "    while ready:",
            "        u = ready.pop()",
            "        for v, w in arcs[u]:",
            "            degree[v] -= 1",
            "            if degree[v] == 0:",
            "                ready.append(v)",
            "        batch = scores[u].items()",
        ]
    else:
        lines += [
            "    queue = [(0, s, start)]",
            "    while queue:",
            "        score, u, key = heappop(queue)",
            "        if scores[u][key] != score:",
            "            continue",
            "        batch = [(key, score)]",
        ]
    lines += [
        "        for state, value in batch:",
        "            allowed = state[0] == k" if exact else "            allowed = True",
        "            accepted = " + ("True", "state[-1] == 0", "state[-1] == 1",
                                      "True", "state[-1] == 1")[history],
        "            if u == t and allowed and accepted:",
    ]
    if dag:
        lines += [
            f"                if best is None or value {op} best:",
            "                    best = value",
        ]
    else:
        lines.append("                return value")
    lines.append("            for v, weight in arcs[u]:")
    if history == 3:
        lines += [
            "                if state[-1] and weight % 2:",
            "                    continue",
        ]
    lines += [
        "                tail = " + ("()", "(1 - state[-1],)", "(1 - state[-1],)",
                                     "(weight % 2,)", "(int(state[-1] or weight == 0),)")[history],
        "                choices = []",
    ]
    if coupon:
        lines += [
            "                used = state[0]",
            "                choices.append((weight, (used,)))",
            "                if used < k:",
            "                    reduced = " + ("0" if coupon == 1 else "weight // 2"),
            "                    choices.append((reduced, (used + 1,)))",
        ]
    else:
        lines.append("                choices.append((weight, ()))")
    lines += [
        "                for price, update in choices:",
        "                    nxt = update + tail",
        "                    total = value + price",
        "                    old = scores[v].get(nxt)",
        f"                    if old is None or total {op} old:",
        "                        scores[v][nxt] = total",
    ]
    if dag:
        lines.append("    return -1 if best is None else best")
    else:
        lines += [
            "                        heappush(queue, (total, v, nxt))",
            "    return -1",
        ]
    return "\n".join(lines)


GRAPH = (
    ("非负权有向图", "有向图允许环，费用非负", "有向边权重都不小于0", "所有权重非负，可走回头路",
     "给定带环图，每条路的价格非负", "非负整数，可以绕圈", "有环也可以，每段权值大于等于零"),
    ("带负权的有向无环图", "权重可正可负，保证不存在环", "有向无环图，边权为任意整数",
     "图中没有回路，也允许负数", "已知是DAG", "有向图无环，可能含负权", "允许负边且不会形成有向环"),
)
GOAL = (
    ("求最小总和", "尽量少花", "使合计费用最低", "最小化总得分", "全部相加后越小越好",
     "求最低成本", "让总开销最少", "最小的累计价值", "求最便宜的路线", "要付出的钱越少越好"),
    ("求最大总和", "尽量多赚", "使合计费用最高", "最大化总得分", "全部相加后越大越好",
     "求最高收益", "让总收入最多", "最大的累计价值", "求收益最多的路线", "能拿到的钱越多越好"),
)


def clauses(fields, rng):
    """Reuse only the two elementary axes of the earlier *training* language."""
    if fields not in set(lessons()):
        raise ValueError("no composite questions in training")
    dag, maximize, coupon, exact, history = fields
    _, discount, condition, _ = descriptions((0, coupon, exact, history, 0), rng, clauses=True)
    return [rng.choice(GRAPH[dag]), rng.choice(GOAL[maximize]), discount, condition]


def corpus(copies=240):
    rng = Random(SEED)
    local, whole = [], []
    for fields in lessons():
        for _ in range(copies):
            parts = clauses(fields, rng)
            for part, selected in zip(parts, ((0,), (1,), (2, 3), (4,)), strict=True):
                target = tuple(x if i in selected and (i != 3 or fields[2]) else IGNORE
                               for i, x in enumerate(fields))
                local.append((part, target))
            rng.shuffle(parts)
            text = "实现solve(n,edges,s,t,k)。" + rng.choice(("。", "，", "；")).join(parts)
            whole.append((text + "。从s到t，无法满足则返回-1。", fields))
    return local, whole
