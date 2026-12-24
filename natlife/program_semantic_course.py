"""Single-extension training only. No joint resource/automaton example or lowering."""

from itertools import product
from random import Random

WIDTHS = (2, 3, 2, 5, 2)
NAMES = ("bidirectional", "rebate", "exact", "monitor", "bottleneck")


def lessons():
    for reverse, cost in product(range(2), repeat=2):
        for action in (0, 1, 2):
            for exact in range(1 + bool(action)):
                for mode in range(1 if action else 5):
                    yield reverse, action, exact, mode, cost


def teaching_program(fields):
    """Build only elementary examples, with one or zero state extensions."""
    reverse, action, exact, mode, cost = fields
    if fields not in set(lessons()):
        raise ValueError("the course has no renderer for product tasks")
    lines = [
        "def solve(n, edges, s, t, k):",
        "    from heapq import heappush, heappop",
        "    graph = [[] for i in range(n)]",
        "    for a, b, w in edges:",
        "        graph[a].append((b, w))",
    ]
    if reverse:
        lines.append("        graph[b].append((a, w))")
    lines += [
        "    base = (s,)",
        "    counter = (0,)" if action else "    counter = ()",
        "    origin = base + counter",
        "    initial = (0,)" if mode else "    initial = ()",
        "    start = origin + initial",
        "    queue = [(0, start)]",
        "    dist = {start: 0}",
        "    while queue:",
        "        value, state = heappop(queue)",
        "        if dist[state] != value:",
        "            continue",
        "        u = state[0]",
        "        allowed = state[1] == k" if exact else "        allowed = True",
        "        at_goal = u == t and allowed",
        "        accepted = " + ("True", "state[-1] == 0", "state[-1] == 1",
                               "True", "state[-1] == 1")[mode],
        "        if at_goal and accepted:",
        "            return value",
        "        for v, price in graph[u]:",
    ]
    if mode == 3:
        lines += ["            if state[-1] and price % 2:", "                continue"]
    lines += [
        "            memory = " + ("()", "(1 - state[-1],)", "(1 - state[-1],)",
                                  "(price % 2,)", "(int(state[-1] or price == 0),)")[mode],
        "            choices = []",
    ]
    if action:
        lines += [
            "            used = state[1]",
            "            choices.append((price, (used,)))",
            "            if used < k:",
            "                reduced = " + ("0" if action == 1 else "price // 2"),
            "                choices.append((reduced, (used + 1,)))",
        ]
    else:
        lines += ["            choices.append((price, ()))"]
    lines += [
        "            for payment, update in choices:",
        "                nxt = (v,) + update + memory",
        "                new = " + ("max(value, payment)" if cost else "value + payment"),
        "                if nxt not in dist or new < dist[nxt]:",
        "                    dist[nxt] = new",
        "                    heappush(queue, (new, nxt))",
        "    return -1",
    ]
    return "\n".join(lines)


def descriptions(fields, rng, clauses=False):
    """Only the elementary operators can occur in the language curriculum."""
    reverse, action, exact, mode, cost = fields
    if action and mode:
        raise ValueError("no joint language lessons")
    pick = rng.choice
    edge = pick("边 公路 航线 线路 通道 路 街道 铁路".split())
    city = pick("城市 车站 站点 村庄 结点 顶点 港口".split())
    noun = pick("原价 边权 费用 价格 原始费用 原始权重 标价 路费 通行费 票价".split())
    direction = pick((
        ("有向图", "有向多重图", "有向边", "定向的", "单向开放", "只能按给定方向走",
         "只允许从u到v", "只可按箭头方向通行", "只能由u驶向v", "单行", "不保证反向可行", "不可逆行"),
        ("无向图", "无向多重图", "无向边", "双向通行", "可以来回走", "允许往返", "两个方向都能走",
         "可正反通行", "双向开放", "u与v互通", "反过来也能走", "两头都可以进出"),
    )[reverse])
    samples = [pick((direction, edge + "是" + direction, city + "之间" + direction,
                     "edges中(u,v,w)的" + edge + direction + "，" + noun + "为非负整数w"))]
    if action:
        limit = pick((
            ("至多k", "最多k", "不超过k", "可以少用，最多有k", "上限k", "可用零至k", "至多用k",
             "拥有k", "有k", "最多使用k", "可以使用不多于k", "不必用光手上的k", "可以用不超过k"),
            ("恰好k", "正好k", "刚好k", "必须用完k", "恰好使用k", "正好用k", "必须用足k",
             "刚好使用k", "要求用满k", "需要消耗全部k", "务必用掉全部k", "必须使用k", "一定要用尽k"),
        )[exact])
        rate = pick((
            ("免费", "免单", "免去全部费用", "不付钱", "价格变为零", "费用降为0", "不花钱",
             "全免", "免票", "免收通行费", "费用清零", "无需支付", "花费为0", "白走"),
            ("半价", "打五折", "减半向下取整", "折半", "按原价一半付费", "五折向下取整",
             "支付w//2", "只付一半", "价格变成floor(w/2)", "支付费用除以2的整数部分"),
        )[action - 1])
        samples.append(pick((limit + "次" + rate, limit + "张" + rate + "券",
                             rate + "机会" + limit + "次", limit + "次机会使当前这条" + edge + rate,
                             limit + "张券，每用一张就" + rate, rate + "优惠可用次数" + limit + "次")))
        if action == 2 and rng.random() < .55:
            samples[-1] += "，小数部分舍去"
    else:
        samples.append(pick(("票价不打折", "不使用优惠", "全部照原价支付", "没有优惠券", "无折扣")))
    if mode in (1, 2):
        parity = pick(("偶数", "偶", "双数", "能被2整除", "为2的倍数") if mode == 1 else
                      ("奇数", "奇", "单数", "除以2余1", "不能被2整除"))
        steps = pick(("走过的边数", "路径长度", "步数", "经过的路段数", "边的条数", "行驶段数", "乘车次数"))
        samples.append(pick((steps + "须为" + parity, "走" + parity + "条" + edge,
                             "最终" + steps + "为" + parity, "经过" + parity + "段")))
    elif mode == 3:
        samples.append(pick(("禁止连续两条" + noun + "为奇数的" + edge, "奇数" + noun + "不可连续",
                             "相邻两段不能都是奇数", "不得接连走两次奇数边", "任意相邻两条边至少一条为偶数",
                             "不能连着两次遇上奇数" + noun, "避免连续经过两条奇数权边")))
    elif mode == 4:
        samples.append(pick(("至少走一条" + noun + "为零的" + edge, "必须经过零权边", "至少一次" + noun + "等于0",
                             "经过至少一条免费的" + edge, "有一段" + noun + "必须是0", "路线必须包含权值为零的边",
                             "途中要有原价为0的路段", "必须包含至少一条零费用边")))
    else:
        samples.append(pick(("没有其他要求", "无额外限制", "路线任意", "不限制经过的边", "边数不限")))
    target = pick((
        ("总费用", "实际支付的总和", "花费之和", "累计花销", "总花费", "累加和", "合计", "实付总额",
         "全程开销", "实付和", "总价", "各段相加", "总成本", "所有费用之和", "一共支付的钱"),
        ("单笔最大值", "最贵一段的费用", "最大边权", "实付最高值", "最大的单次开销", "各段费用的最大值",
         "单次支付峰值", "最贵一次", "最高的实付金额", "最贵路段价格", "最大单笔", "各段支付上限"),
    )[cost])
    samples.append(pick(("最小化" + target, "让" + target + "尽可能小", "求最小" + target, "答案取" + target + "的最小值")))
    if clauses:
        return samples
    rng.shuffle(samples)
    samples += [pick(("无解返回-1", "到不了就输出-1", "不可达时结果为-1"))]
    pre = pick(("实现solve(n,edges,s,t,k)。", "请编写Python程序。", "有n个" + city + "。", "从s出发去t。"))
    return pre + pick(("。", "；", "，", "。 ")).join(samples) + "。"


def corpus(seed, copies):
    rng = Random(seed)
    return [(descriptions(key, rng), key) for key in lessons() for _ in range(copies)]

