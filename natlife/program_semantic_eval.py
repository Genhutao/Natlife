"""Frozen product-course split. The training entry points do not import this module."""

from itertools import product
from random import Random

from .program_semantic_course import descriptions

# Public operator labels communicated before a separate author wrote the eight items.
EXTERNAL = [
    (0, 1, 0, 1, 0), (0, 1, 0, 2, 0),
    (1, 2, 1, 3, 0), (1, 2, 1, 3, 1),
    (0, 1, 1, 4, 1), (0, 1, 0, 4, 1),
    (1, 2, 0, 2, 0), (0, 2, 0, 2, 0),
]
PRODUCTS = list(product(range(2), (1, 2), range(2), range(1, 5), range(2)))


def questions():
    from .program_semantic_blind import TEXTS
    if len(TEXTS) != len(EXTERNAL):
        raise ValueError("author split changed")
    texts = list(TEXTS)
    rng = Random(610031)
    for direction, rebate, exact, mode, cost in PRODUCTS:
        parts = descriptions((direction, rebate, exact, 0, cost), rng, clauses=True)
        parts[2] = descriptions((direction, 0, 0, mode, cost), rng, clauses=True)[2]
        rng.shuffle(parts)
        texts.append("solve(n,edges,s,t,k)，从s到t。" + "。".join(parts) + "。无法满足则返回-1。")
    if len(set(texts)) != len(texts):
        raise ValueError("duplicate question")
    return texts


def small_inputs():
    rng = Random(557033)
    yield [1, [], 0, 0, 0]
    yield [2, [], 0, 1, 2]
    yield [2, [[1, 0, 7]], 0, 1, 1]
    yield [1, [[0, 0, 3], [0, 0, 0]], 0, 0, 3]
    yield [3, [[0, 1, 3], [0, 1, 8], [1, 2, 5], [1, 1, 0]], 0, 2, 1]
    yield [3, [[0, 1, 10**9], [1, 2, 10**9 - 1]], 0, 2, 1]
    for _ in range(90):
        n = rng.randrange(1, 8)
        e = [[rng.randrange(n), rng.randrange(n), rng.randrange(10)] for _ in range(rng.randrange(3*n+1))]
        yield [n, e, rng.randrange(n), rng.randrange(n), rng.randrange(4)]


def oracle(fields, args):
    """Edge-list relaxation by walk length, independent of the emitted queue search."""
    bidir, rate, exact, mode, peak = fields
    n, edges, start, target, k = args
    arcs = list(edges)
    if bidir:
        arcs.extend([v, u, w] for u, v, w in edges)
    best = {(start, k, False): 0}
    for _ in range(2*n*(k+1)-1):
        new = best.copy()
        for (node, left, bit), total in best.items():
            for u, v, price in arcs:
                if node != u or (mode == 3 and bit and price % 2):
                    continue
                if mode <= 2:
                    mark = not bit
                elif mode == 3:
                    mark = bool(price % 2)
                else:
                    mark = bit or price == 0
                for spend in range(min(1, left) + 1):
                    paid = price if not spend else (price >> 1 if rate == 2 else 0)
                    value = max(total, paid) if peak else total + paid
                    key = v, left-spend, mark
                    new[key] = min(new.get(key, value), value)
        if new == best:
            break
        best = new
    return min((x for (v, left, flag), x in best.items() if v == target
                and (not exact or left == 0) and (mode == 3 or flag == (mode != 1))), default=-1)


def vectors(fields):
    tests = [(args, oracle(fields, args)) for args in small_inputs()]
    # Both path parities. Even in the undirected case, a detour only adds
    # nonnegative payments and an even number of steps.
    _, rebate, _, mode, peak = fields
    for length in (400, 401):
        args = [length+1, [[i, i+1, 4 if i else 0] for i in range(length)], 0, length, 5]
        expected = 4 if peak else 4*(length-1) - 5*(4 if rebate == 1 else 2)
        if mode <= 2 and length % 2 != mode-1:
            expected = -1
        tests.append((args, expected))
    # Before any execution, the original 98 vectors failed the protocol's
    # pair-distinguishability check. Keep all of them and add this edge case.
    singleton = [2, [[0, 1, 0]], 0, 1, 2]
    tests.append((singleton, oracle(fields, singleton)))
    return tests

