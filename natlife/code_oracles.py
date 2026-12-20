"""Small-input exhaustive references. Never include these functions in training or inference."""

from collections import Counter
from itertools import combinations, product
from random import Random


def spans(a):
    for i in range(len(a)):
        for j in range(i + 1, len(a) + 1):
            yield a[i:j]


def shortest(a, k):
    return min((len(part) for part in spans(a) if sum(part) >= k), default=-1)


def pairs(a):
    return sum(x > 2 * y for x, y in combinations(a, 2))


def histogram(a):
    return max((min(part) * len(part) for part in spans(a)), default=0)


def cover(s, t):
    return min((p for p in spans(s) if not (Counter(t) - Counter(p))), key=len, default="")


def match(s, p):
    # Enumerate feasible repetition counts independently of dynamic programming.
    if not p:
        return not s
    if p[1:2] != "*":
        return bool(s) and p[0] in (s[0], ".") and match(s[1:], p[1:])
    for i in range(len(s) + 1):
        if match(s[i:], p[2:]):
            return True
        if i < len(s) and p[0] not in (".", s[i]):
            break
    return False


def split_cost(a, k):
    def cost(cuts):
        return max(sum(a[i:j]) for i, j in zip((0,) + cuts, cuts + (len(a),)))

    return min(map(cost, combinations(range(1, len(a)), k - 1)))


def words_at(s, words):
    if not words:
        return []
    w = len(words[0])
    n = w * len(words)
    return [
        i
        for i in range(len(s) - n + 1)
        if sorted(s[j : j + w] for j in range(i, i + n, w)) == sorted(words)
    ]


def rain(h):
    if not h or not h[0]:
        return 0
    m, n = len(h), len(h[0])
    total = 0
    for z in range(1, max(map(max, h)) + 1):
        wet = {(i, j) for i, j in product(range(m), range(n)) if h[i][j] < z}
        leak = [(i, j) for i, j in wet if i in (0, m - 1) or j in (0, n - 1)]
        while leak:
            i, j = leak.pop()
            if (i, j) in wet:
                wet.remove((i, j))
                leak.extend(((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)))
        total += len(wet)
    return total


def profit(a, k):
    return max(
        sum(deal[1::2]) - sum(deal[::2])
        for count in range(min(k, len(a) // 2) + 1)
        for deal in combinations(a, count * 2)
    )


def ranged(a, lo, hi):
    return sum(lo <= sum(part) <= hi for part in spans(a))


ORACLES = (shortest, pairs, histogram, cover, match, split_cost, words_at, rain, profit, ranged)

# Small tests reveal semantic failures. They cannot certify a time bound.
SMOKE = (
    [([5], 3), ([2, -1, 2], 3), ([-5, -4], 1), ([10, -9, 2], 3)],
    [([],), ([1, 3, 2, 3, 1],), ([-5, -5],), ([2, 1],)],
    [([],), ([2, 1, 5, 6, 2, 3],), ([0, 0],), ([5, 5],)],
    [("acaab", "aa"), ("abc", "z"), ("abxba", "ab"), ("aaa", "aa")],
    [("ab", "ba"), ("", "a*"), ("aab", "c*a*b"), ("aa", ".*"), ("abc", "a.c")],
    [([7, 2, 5, 10, 8], 2), ([0, 0], 2), ([1, 2], 1), ([3, 6, 1], 3)],
    [("foo", ["foo"]), ("aaaaaa", ["aa", "aa"]), ("x", ["abc"]), ("ababa", ["ba", "ba"])],
    [
        ([[4, 4, 4], [4, 1, 4], [4, 4, 4]],),
        ([[3, 3, 3], [3, 0, 1], [3, 3, 3]],),
        ([[0]],),
        ([[3, 7], [1, 1]],),
    ],
    [([1, 4], 1), ([3, 2, 6, 5, 0, 3], 2), ([3, 2, 1], 3), ([2, 2], 1)],
    [([1], 1, 1), ([-2, 5, -1], -2, 2), ([0, 0], 0, 0), ([], 0, 0)],
)


def examples(task, *, seed=1729, count=64):
    """Generate independent inputs and reference values before any submission is evaluated."""
    if not 0 <= task < len(ORACLES) or count < 0:
        raise ValueError("invalid task or case count")
    rng = Random(seed + task)

    def word(n):
        return "".join(rng.choices("abc", k=n))

    def sample():
        n = rng.randint(1, 10)
        a = [rng.randint(-7, 7) for _ in range(n)]
        nonnegative = list(map(abs, a))
        if task == 0:
            return a, rng.randint(1, 14)
        if task == 1:
            return (a,)
        if task == 2:
            return (nonnegative,)
        if task == 3:
            return word(n), word(rng.randint(1, 5))
        if task == 4:
            return word(n // 2), "".join(
                rng.choice("abc.") + rng.choice(("*", "")) for _ in range(rng.randrange(6))
            )
        if task == 5:
            return nonnegative, rng.randint(1, n)
        if task == 6:
            w = rng.randint(1, 3)
            parts = [word(w) for _ in range(rng.randint(1, 4))]
            x = word(n) if rng.randrange(2) else word(n // 2) + "".join(parts) + word(1)
            rng.shuffle(parts)
            return x, parts
        if task == 7:
            cols = rng.randint(1, 6)
            return ([[rng.randint(0, 8) for _ in range(cols)] for _ in range(rng.randint(1, 6))],)
        if task == 8:
            return nonnegative, rng.randint(1, n)
        return a, *sorted((rng.randint(-10, 10), rng.randint(-10, 10)))

    for args in (*SMOKE[task], *(sample() for _ in range(count))):
        yield args, ORACLES[task](*args)
