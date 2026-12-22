"""Independent finite enumerations for the new suite. Imported only after sealing.

These helpers evaluate small mathematical objects. No model program, generated
string or training example is passed to them.
"""

from itertools import combinations, pairwise, product
from random import Random


def cost(a, k):
    def score(cuts):
        edges = (0, *cuts, len(a))
        spans = [a[i:j] for i, j in pairwise(edges)]
        return sum((max(s) - min(s)) ** 2 for s in spans)

    return min(score(c) for c in combinations(range(1, len(a)), k - 1))


def jumps(a):
    if len(a) < 2:
        return 0
    totals = []
    last = len(a) - 1
    for length in range((last + 1) // 2, last + 1):
        for steps in product((1, 2), repeat=length):
            if sum(steps) != last or any(i == j == 2 for i, j in pairwise(steps)):
                continue
            points = [sum(steps[:i]) for i in range(len(steps) + 1)]
            totals.append(sum(abs(a[x] - a[y]) for x, y in pairwise(points)))
    return min(totals)


def intervals(a):
    for i, j in combinations(range(len(a) + 1), 2):
        yield a[i:j]


def bounded(a, k):
    return max(
        (sum(s) - abs(s[0] - s[-1]) for s in intervals(a) if len(s) <= k), default=0
    )


def mismatches(s, t):
    return max(
        (
            len(x)
            for x in intervals(s)
            for y in intervals(t)
            if len(x) == len(y) and sum(a != b for a, b in zip(x, y, strict=True)) <= 1
        ),
        default=0,
    )


def ring(a):
    n = len(a)
    return max(
        sum(a[i] for i in positions)
        for k in range(n + 1)
        for positions in combinations(range(n), k)
        if all(3 <= j - i <= n - 3 for i, j in combinations(positions, 2))
    )


def paths(g):
    rows, cols = len(g), len(g[0])
    moves = range(rows + cols - 2)
    count = 0
    for down in combinations(moves, rows - 1):
        marks = 0
        i = j = 0
        for step in moves:
            i += int(step in down)
            j += int(step not in down)
            marks += g[i][j]
        count += int(marks == 1)
    return count


def peak(a):
    scores = []
    for n in range(3, len(a) + 1):
        for seq in combinations(a, n):
            signs = [int(x < y) - int(x > y) for x, y in pairwise(seq)]
            if any(signs == [1] * i + [-1] * (n - 1 - i) for i in range(1, n - 1)):
                scores.append(sum(seq))
    return max(scores, default=0)


def count(a, k):
    return sum(sum(x > 0 for x in s) == k and min(s) < 0 for s in intervals(a))


def vectors(index, seed):
    oracle = (cost, jumps, bounded, mismatches, ring, paths, peak, count)[index]
    rng = Random(seed + index)
    arrays = [
        [],
        [5],
        [-2],
        [-5, -1, -3],
        [1, 1, 1],
        [0, 0, 0, 0],
        [-2, 3, 0, 5, -4],
        [6, 0, 0, 7, 4, 0, 1],
    ]
    texts = [
        ("", ""),
        ("a", ""),
        ("a", "a"),
        ("a", "b"),
        ("aaa", "bbb"),
        ("aba", "aca"),
        ("abc", "baa"),
    ]
    grids = [
        [[0]],
        [[0, 0]],
        [[0, 1, 0]],
        [[0], [1], [1], [0]],
        [[0, 1], [1, 0]],
        [[0, 1, 0], [0, 0, 0]],
    ]

    def draw(i):
        if index == 3:

            def word():
                return "".join(rng.choices("abcd", k=rng.randrange(9)))

            return list(texts[i]) if i < len(texts) else [word(), word()]
        if index == 5:
            if i < len(grids):
                return [grids[i]]
            h, w = rng.randint(2, 5), rng.randint(2, 5)
            g = [rng.choices((0, 1), weights=(2, 1), k=w) for _ in range(h)]
            g[0][0] = g[-1][-1] = 0
            return [g]
        a = (
            arrays[i]
            if i < len(arrays)
            else [rng.randint(-7, 7) for _ in range(rng.randint(2, 9))]
        )
        if index == 0:
            a = a or [0]
            return [a, rng.randint(1, len(a))]
        if index in (2, 7):
            return [a, rng.randint(1, max(1, len(a) + 1 if index == 2 else 3))]
        return [a]

    results = []
    visited = set()
    for j in range(1000):
        args = draw(j)
        if repr(args) not in visited:
            visited.add(repr(args))
            results.append((args, oracle(*args)))
            if len(results) == 32:
                return results
    raise ValueError("insufficient distinct cases")
