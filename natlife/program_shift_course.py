"""Local constraints only. The two new examples are plain, bounded walks.

Each teaches the same interface for scores as the original graph programs.
No demonstration contains a bounded walk with a coupon or a path condition.
"""

from .program_general_course import WIDTHS
from .program_general_fit import training_data

DIMS = (3, *WIDTHS[1:])


def records():
    yield from training_data()[0]
    for maximize, comparison in enumerate(("<", ">")):
        # The movement budget is taught by counting rounds, not by running
        # an unbounded queue on signed costs. Visit all candidates of a round
        # before advancing to the next, including returns to the target.
        yield (
            (2, maximize, 0, 0, 0),
            f"""def solve(n, edges, s, t, k):
    arcs = [[] for i in range(n)]
    for a, b, w in edges:
        arcs[a].append((b, w))
    counter = ()
    memory = ()
    start = counter + memory
    scores = [{{}} for i in range(n)]
    scores[s][start] = 0
    best = None
    for distance in range(n):
        batch = [(i, key, cost) for i in range(n) for key, cost in scores[i].items()]
        scores = [{{}} for i in range(n)]
        for u, state, value in batch:
            allowed = True
            accepted = True
            if u == t and allowed and accepted:
                if best is None or value {comparison} best:
                    best = value
            if distance == n - 1:
                continue
            for v, weight in arcs[u]:
                tail = ()
                choices = []
                choices.append((weight, ()))
                for price, update in choices:
                    nxt = update + tail
                    total = value + price
                    old = scores[v].get(nxt)
                    if old is None or total {comparison} old:
                        scores[v][nxt] = total
    return -1 if best is None else best""",
        )
