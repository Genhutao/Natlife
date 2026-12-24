"""Signed walks with a step budget. No training code imports this module.

All walk lengths up to n-1 are eligible, including walks that reach the
destination, leave it and return. The oracle enumerates concrete walks,
then checks all coupon choices against a second analytical calculation.
"""

from random import Random

from . import program_general_eval as prior

BOUNDED = (
    "实现 solve(n, edges, s, t, k)。顶点编号从0到n-1。每个(u,v,w)是从u到v的一段，"
    "有向多重图中允许有环和负权，w是整数。可以反复经过同一点或边，包括起点、终点，"
    "但总共最多走n-1段。求从s走到t的方案，起终点可相同，空路合计为0。"
    "每次通过一段至多用一张券。路线的限制检查原始权值。取整一律向负无穷，"
    "无可行路线返回-1。"
)


def groups():
    # The contributor's cases stay separate from familiar development texts.
    from .program_shift_blind import cases

    fresh = tuple(cases())
    labels, prose = zip(*fresh, strict=True)
    if not all(f in prior.PRODUCTS for f in labels):
        raise ValueError("unsupported blind setting")
    if len(set(prose)) != len(prose) or any(not s.strip() for s in prose):
        raise ValueError("invalid blind question")
    yield "blind_dag", tuple(labels), [prior.SHARED + s for s in prose]
    yield "blind_bounded", tuple((2, *f[1:]) for f in labels), [BOUNDED + s for s in prose]
    base = prior.questions()
    n = len(prior.AUTHOR)
    yield "prior_author", prior.LABELS[:n], base[:n]
    yield "prior_recombined", prior.PRODUCTS, base[n:]
    yield (
        "bounded_recombined",
        tuple((2, *f[1:]) for f in prior.PRODUCTS),
        [BOUNDED + s.removeprefix(prior.SHARED) for s in base[n:]],
    )


def inputs():
    # Empty walk, self-loop, revisit destination, unreachable, repeated
    # edge and parallel arcs. All vertices count towards the walk budget.
    yield [1, [[0, 0, -2]], 0, 0, 0]
    yield [1, [], 0, 0, 1]
    yield [6, [[1, 2, -2], [2, 1, 1], [2, 2, 3]], 1, 2, 2]
    yield [7, [[0, 1, -1], [1, 2, 4], [2, 1, 5], [1, 1, 0]], 0, 1, 3]
    yield [4, [[0, 1, 1], [1, 0, 0], [0, 2, -4]], 0, 3, 1]
    yield [4, [[1, 0, 5], [0, 1, -4], [1, 1, 0], [1, 0, -2]], 1, 1, 2]
    yield [6, [[5, 2, 0], [2, 2, -1], [2, 1, 10**9], [1, 3, 1 - 10**9]], 5, 3, 4]
    yield [6, [[2, 4, 0], [4, 5, 5], [5, 4, 0], [4, 4, -7], [4, 4, 9]], 2, 5, 2]
    r = Random(789964)
    for i in range(92):
        n = r.randrange(2, 8)
        order = r.sample(range(n), n)
        arcs = []
        for j, a in enumerate(order):
            # The ring plus at most one extra edge bounds the enumeration.
            if i % 4 or r.random() < 0.5:
                arcs.append([a, order[(j + 1) % n], r.randint(-9, 9)])
            if r.random() < 0.78:
                arcs.append([a, r.randrange(n), r.choice((0, r.randint(-7, 8)))])
        r.shuffle(arcs)
        s, t = r.randrange(n), r.randrange(n)
        yield [n, arcs, s, t, r.randrange(5)]


def enumerate_walks(args):
    n, edges, s, t, _ = args

    def visit(node, stack):
        if node == t:
            yield stack
        if len(stack) < n - 1:
            for a, b, w in edges:
                if a == node:
                    yield from visit(b, (*stack, w))

    yield from visit(s, ())


def vector_bank():
    dag = dict(zip(prior.PRODUCTS, prior.vectors()[len(prior.AUTHOR) :], strict=True))
    bounded = {(2, *k[1:]): [] for k in prior.PRODUCTS}
    for args in inputs():
        routes = tuple(enumerate_walks(args))
        for f, tests in bounded.items():
            tests.append((args, prior.oracle(f, routes, args[-1])))
    # Exponentially many equally weighted walks, analytically checked
    # with all intermediate positions supported by distinct nodes.
    for length in (35, 36):
        args, weights = prior.layered(length)
        for f, tests in bounded.items():
            _, maximum, coupon, exact, mode = f
            optimum = prior.by_gains(weights, args[-1], coupon, exact, maximum)
            tests.append((args, optimum if prior.legal(weights, mode) else -1))
    if len({tuple(y for _, y in tests) for tests in bounded.values()}) != len(bounded):
        raise ValueError("ineffective bounded tests")
    return {**dag, **bounded}
