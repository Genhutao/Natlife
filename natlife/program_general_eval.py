"""Development prompts and independent path enumeration. Never imported by training."""

from itertools import combinations, product
from random import Random

from .program_general_course import clauses

AUTHOR = (
    ((1, 0, 1, 0, 1), "我想找一条走偶数段就能到的路，算完账越便宜越好。手头有 k 张免单券，一张能把一段的费用抹掉，没必要都用完。最低得付多少？"),
    ((1, 0, 1, 0, 2), "这次要走奇数段才能交差。随身那 k 张券每用一张就能让一段按零计费，剩几张都行。把一路的费用加起来，最少能花多少？"),
    ((1, 1, 2, 1, 3), "这趟请帮我冲最高总分。k 张券一张也不能剩，打券的那段分数除以二再向下取整。另外，两段原分都是奇数的话，可不能挨着走。"),
    ((1, 1, 2, 1, 4), "路上至少得碰到一次本来就记零分的路段。还得正好挑 k 段，把各自的分值减半，不整除时取较小的整数。这样一路攒下来最多能有多少分？"),
    ((1, 1, 1, 1, 1), "走到终点时，走过的段数要能平分成两半。还必须选足 k 段把分数全部改为零。替我挑一条合计得分尽量高的路，报一下最高分。"),
    ((1, 1, 1, 0, 1), "我只考虑走了偶数段的路线。最多能让其中 k 段不计分，一段也不选也行。剩下的分数合起来，能凑出的最大值是多少？"),
    ((1, 0, 2, 0, 2), "我要一条段数为奇数的省钱路线。最多可以用 k 次半价优惠，优惠那一段的费用要按折半后向下取整来算。最终总账最低能到多少？"),
    ((1, 1, 2, 0, 2), "走过的路段两两配对，最后得恰好落单一段。可以挑不超过 k 段，每段的分数都对半折算并向下取整。我关心的是整条路线能拿到的最高总分。"),
)
PRODUCTS = tuple(product((1,), range(2), (1, 2), range(2), (1, 2, 3, 4)))
LABELS = tuple(f for f, _ in AUTHOR) + PRODUCTS
SHARED = (
    "实现 solve(n, edges, s, t, k)。顶点编号从0到n-1。给定有向无环多重图，"
    "edges 的每一项(u,v,w)表示从u到v的一段，w为整数，可能为负。"
    "从s走到t，起终点可相同，空路合计为0。每段至多使用一张券，"
    "路线的限制一律检查原始权值。涉及取整时均向负无穷取整。无可行路线返回-1。"
)


def questions():
    """Same shared instructions in both groups, with independent wordings."""
    rng = Random(671267)
    texts = [SHARED + q for _, q in AUTHOR]
    for graph, goal, coupon, exact, history in PRODUCTS:
        objective = clauses((graph, goal, 0, 0, 0), rng)[1]
        rebate = clauses((0, 0, coupon, exact, 0), rng)[2]
        rule = clauses((0, 0, 0, 0, history), rng)[3]
        parts = [objective, rebate, rule]
        rng.shuffle(parts)
        texts.append(SHARED + "。".join(parts) + "。")
    if len(set(texts)) != len(LABELS):
        raise ValueError("duplicate question")
    return texts


def small_inputs():
    # Empty walks, disconnected components, parallel arcs and an early-exit trap.
    yield [1, [], 0, 0, 0]
    yield [1, [], 0, 0, 2]
    yield [3, [[1, 0, -3]], 0, 2, 1]
    yield [2, [[1, 0, -3]], 1, 0, 1]
    yield [2, [[1, 0, 0]], 1, 0, 2]
    yield [3, [[0, 2, 0], [0, 1, 3], [1, 2, -10]], 0, 2, 0]
    yield [4, [[3, 0, -9], [3, 0, 7], [0, 1, 0], [0, 1, 5], [2, 3, 8]], 3, 1, 1]
    yield [4, [[0, 1, -10**9], [1, 2, -5], [2, 3, 10**9 - 1]], 0, 3, 2]
    rng = Random(867671)
    for i in range(92):
        n = rng.randrange(2, 9)
        order = rng.sample(range(n), n)
        arcs = []
        for a, b in combinations(range(n), 2):
            if (i % 2 == 0 and b == a + 1) or rng.random() < .25:
                for _ in range(1 + int(rng.random() < .15)):
                    arcs.append([order[a], order[b], rng.randint(-8, 8)])
        rng.shuffle(arcs)
        s, t = (order[0], order[-1]) if i % 4 != 3 else rng.sample(order, 2)
        yield [n, arcs, s, t, rng.randrange(5)]


def paths(args):
    """Enumerate complete walks. No score table, dominance pruning or queue."""
    n, edges, start, target, _ = args
    outgoing = [[] for _ in range(n)]
    for a, b, weight in edges:
        outgoing[a].append((b, weight))

    def walk(node, prefix):
        if len(prefix) >= n:
            raise ValueError("not a DAG")
        if node == target:
            yield prefix
        else:
            for dest, weight in outgoing[node]:
                yield from walk(dest, prefix + (weight,))

    yield from walk(start, ())


def legal(weights, mode):
    if mode in (1, 2):
        return len(weights) % 2 == mode-1
    if mode == 3:
        return all(not (a % 2 and b % 2) for a, b in zip(weights, weights[1:]))
    if mode == 4:
        return 0 in weights
    raise ValueError("unsupported history")


def payments(weights, k, coupon, exact):
    for count in range(k if exact else 0, min(k, len(weights))+1):
        for selected in combinations(range(len(weights)), count):
            yield sum(w if i not in selected else (0 if coupon == 1 else w // 2)
                      for i, w in enumerate(weights))


def by_gains(weights, k, coupon, exact, maximize):
    """Analytical optimum when every route gives the same weight sequence."""
    if exact and len(weights) < k:
        return None
    savings = sorted((w if coupon == 1 else -(-w // 2) for w in weights), reverse=not maximize)
    if not exact:
        savings = [x for x in savings if (x < 0 if maximize else x > 0)]
    return sum(weights) - sum(savings[:k])


def oracle(fields, routes, k):
    _, maximize, coupon, exact, mode = fields
    choose = max if maximize else min
    candidates = []
    for weights in routes:
        if legal(weights, mode):
            best = choose(payments(weights, k, coupon, exact), default=None)
            if best != by_gains(weights, k, coupon, exact, maximize):
                raise ValueError("coupon oracle disagreement")
            if best is not None:
                candidates.append(best)
    return choose(candidates, default=-1)


def layered(length):
    """Two vertices per internal layer, 2**(length-1) complete walks."""
    weights = [(0, -5, 2, 9, 4, -2)[i % 6] for i in range(length)]
    n = 2*length
    nodes = Random(806069+length).sample(range(n), n)
    layers = [[nodes[0]]] + [nodes[2*i-1:2*i+1] for i in range(1, length)] + [[nodes[-1]]]
    edges = [[a, b, w] for i, w in enumerate(weights) for a in layers[i] for b in layers[i+1]]
    return [n, edges[::-1], nodes[0], nodes[-1], 5], weights


def vectors():
    data = {fields: [] for fields in PRODUCTS}
    for args in small_inputs():
        routes = tuple(paths(args))
        for f in PRODUCTS:
            data[f].append((args, oracle(f, routes, args[-1])))
    for length in (399, 400):
        args, weights = layered(length)
        for f in PRODUCTS:
            _, maximize, coupon, exact, mode = f
            value = by_gains(weights, args[-1], coupon, exact, maximize) if legal(weights, mode) else -1
            data[f].append((args, value))
    outcomes = {tuple(y for _, y in tests) for tests in data.values()}
    if len(outcomes) != len(data):
        raise ValueError("at least two meanings are indistinguishable")
    return [data[f] for f in LABELS]
