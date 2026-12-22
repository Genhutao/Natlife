"""Independent finite enumerations for new rules. Loaded strictly after prediction sealing."""

from itertools import combinations, pairwise
from random import Random


def alternate(a, k):
    return max(
        sum(x if j % 2 == 0 else -x for j, x in enumerate(seq))
        for seq in combinations(a, k)
    )


def equal_ends(a):
    return sum(
        a[i] == a[j] and sum(a[i : j + 1]) > 0
        for i, j in combinations(range(len(a)), 2)
    )


def turns(g, k):
    n, m = len(g), len(g[0])
    steps = range(n + m - 2)

    def cost(down):
        i = j = 0
        value = g[0][0]
        for pos in steps:
            i += int(pos in down)
            j += int(pos not in down)
            if pos and ((pos in down) != ((pos - 1) in down)):
                value += k
            value += g[i][j]
        return value

    return min(cost(d) for d in combinations(steps, n - 1))


def separated(s, t):
    return sum(
        all(b - a > 1 for a, b in pairwise(ids)) and "".join(s[i] for i in ids) == t
        for ids in combinations(range(len(s)), len(t))
    )


def adjacent(a):
    gains = [abs(a[i] - a[i + 1]) for i in range(len(a) - 1)]
    return max(
        sum(gains[i] for i in ids)
        for size in range(len(gains) + 1)
        for ids in combinations(range(len(gains)), size)
        if all(j - i >= 3 for i, j in pairwise(ids))
    )


def parity(n, edges):
    totals = []

    def walk(i, prior, value):
        if i == n - 1:
            totals.append(value)
            return
        for u, v, w in edges:
            if u == i and w % 2 != prior:
                walk(v, w % 2, value + w)

    walk(0, None, 0)
    return min(totals, default=-1)


def examples(index, seed):
    rng = Random(seed + 37 * index)
    oracle = (alternate, equal_ends, turns, separated, adjacent, parity)[index]

    def draw(j):
        if index == 2:
            if j == 0:
                return [[[3]], 0]
            h, w = rng.randint(1, 5), rng.randint(1, 5)
            return [
                [[rng.randint(-4, 8) for _ in range(w)] for _ in range(h)],
                rng.randrange(8),
            ]
        if index == 3:
            fixed = [
                ("", ""),
                ("abc", ""),
                ("aaa", "aa"),
                ("ab", "ab"),
                ("abc", "ac"),
                ("ababa", "aa"),
            ]
            if j < len(fixed):
                return list(fixed[j])
            return ["".join(rng.choices("ab", k=rng.randrange(n))) for n in (10, 5)]
        if index == 5:
            fixed = [
                [1, []],
                [2, []],
                [2, [[0, 1, 5]]],
                [3, [[0, 1, 2], [1, 2, 4]]],
                [3, [[0, 1, 2], [1, 2, 3]]],
            ]
            if j < len(fixed):
                return fixed[j]
            n = rng.randint(3, 8)
            return [
                n,
                [
                    [u, v, rng.randint(1, 10)]
                    for u, v in combinations(range(n), 2)
                    if rng.random() < 0.55
                ],
            ]
        fixed = [
            [],
            [4],
            [-2],
            [-1, -1],
            [1, 1],
            [3, -1, 3],
            [0, 0, 0, 0],
            [3, 8, 0, -4, 6, 0],
        ]
        a = (
            fixed[j]
            if j < len(fixed)
            else [rng.randint(-4, 4) for _ in range(rng.randint(3, 9))]
        )
        return [a, rng.randint(0, len(a))] if index == 0 else [a]

    out = []
    seen = set()
    for j in range(800):
        args = draw(j)
        if repr(args) not in seen:
            seen.add(repr(args))
            out.append((args, oracle(*args)))
            if len(out) == 24:
                return out
    raise ValueError("could not build enough independent cases")
