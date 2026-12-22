"""A small algebra for finite ordered collections.

The learned reader predicts typed operations. The emitter only knows those
operations, never a request, exercise key, course, example input or expected
answer. A compiled submission is reported separately from free Python decoding.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, fields
from textwrap import dedent, indent

# z = l*x_i + r*x_j, with i < j. Prefix scans share this coordinate system.
AFFINE = {
    "rise": (-1, 1),
    "fall": (1, -1),
    "add": (1, 1),
    "forward2": (-2, 1),
    "backward2": (1, -2),
    "forward3": (-3, 1),
    "backward3": (1, -3),
    "double_l": (2, -1),
    "double_r": (-1, 2),
}
# Integer predicate bounds, inclusive.
BOUNDS = {
    "above": ("b + 1", None),
    "below": (None, "b - 1"),
    "ge": ("b", None),
    "le": (None, "b"),
    "equal": ("b", "b"),
    "between": ("b", "c"),
    "inside": ("b + 1", "c - 1"),
    "left_closed": ("b", "c - 1"),
    "right_closed": ("b + 1", "c"),
    "positive": ("1", None),
    "negative": (None, "-1"),
    "nonnegative": ("0", None),
    "nonpositive": (None, "0"),
}
ORDERS = ("positive", "negative", "nonnegative", "nonpositive")
RANK = ("small", "large")
FOLDS = ("number", "gap_total", "shortest", "longest")
SCANS = ("sum", "minimum", "maximum", "spread")
WEIGHTS = ("unit", "value", "width")
MODULI = (0, 1000000007, 998244353)


@dataclass(frozen=True, order=True)
class Relation:
    view: str
    measure: str
    where: str
    reduce: str
    empty: int = 0
    mod: int = 0

    def __post_init__(self):
        if self.empty not in (0, -1) or self.mod not in MODULI:
            raise ValueError("invalid scalar")
        if self.empty and self.reduce not in ("shortest", "longest"):
            raise ValueError("redundant neutral value")
        if self.mod and self.reduce not in ("ways", "number", "gap_total", "total", "weighted"):
            raise ValueError("modulus before comparison")
        if self.view in ("chain", "schedule"):
            allowed = ORDERS if self.view == "chain" else ("positive", "nonnegative")
            valid = (
                self.measure in (WEIGHTS if self.view == "schedule" else WEIGHTS[:2])
                and self.where in allowed
                and self.reduce in ("best", "ways")
            )
        elif self.view == "span" and self.measure in SCANS[1:]:
            valid = self.where == "all" and (
                self.reduce in ("total", "weighted")
                or self.reduce == "peak"
                and self.measure != "spread"
            )
        else:
            valid = (
                (self.view == "span" and self.measure == "sum")
                or (self.view == "pair" and self.measure in (*AFFINE, "absolute"))
            ) and (
                self.where in BOUNDS
                and self.reduce in FOLDS
                or self.where == "all"
                and self.reduce in RANK
            )
        if not valid:
            raise ValueError("ill-typed relation")

    @property
    def arity(self):
        if self.reduce in RANK:
            return 2
        if self.where in ORDERS or self.where == "all":
            return 1
        return 3 if self.where in ("between", "inside", "left_closed", "right_closed") else 2

    def tokens(self):
        return tuple(getattr(self, k.name) for k in fields(self))


class Block:
    """Only emit fixed operators and validated numeric literals."""

    def __init__(self, plan):
        self.plan = plan
        self.lines = ["def solve(" + ", ".join("abc"[: plan.arity]) + "):"]
        self.level = 1

    def add(self, source):
        self.lines.append(indent(dedent(source).strip(), "    " * self.level))

    def result(self, value):
        mod = self.plan.mod
        self.add(f"return ({value}) % {mod}" if mod else f"return {value}")

    def render(self):
        code = "\n".join(self.lines)
        return ast.unparse(ast.parse(code))


def scale(n, x):
    if n == 1:
        return x
    if n == -1:
        return f"-({x})"
    return f"{n} * ({x})"


def affine(plan):
    return AFFINE.get(plan.measure, (-1, 1))


def limits(plan):
    if plan.reduce in RANK:
        return None, "probe"
    return BOUNDS[plan.where]


def shortest(out):
    # Scan the non-dominated frontier of earlier coordinates. Once matched,
    # an index can never get closer by waiting for another right endpoint.
    lo, hi = limits(out.plan)
    l, r = affine(out.plan)
    if hi is not None:
        l, r, lo = -l, -r, f"-({hi})"
    out.add(f"""
        candidates = []
        head = 0
        answer = len(xs) + 1
        for j, x in enumerate(xs):
            need = {lo} - ({scale(r, "x")})
            while head < len(candidates) and candidates[head][0] >= need:
                answer = min(answer, j - candidates[head][1])
                head += 1
            y = {scale(l, "x")}
            while head < len(candidates) and candidates[-1][0] <= y:
                candidates.pop()
            candidates.append((y, j))
    """)
    out.result(f"answer if answer <= len(xs) else {out.plan.empty}")


def bands(plan):
    """Map predicate on z to a disjoint union of closed left-key ranges."""
    lo, hi = limits(plan)
    _, r = affine(plan)
    if plan.measure != "absolute":
        offset = scale(-r, "x")
        return [
            (
                None if lo is None else f"({lo}) + ({offset})",
                None if hi is None else f"({hi}) + ({offset})",
            )
        ]
    cut = f"max(0, {lo})" if lo is not None else "0"
    # Keep the zero difference on the left only.
    return [
        (None if hi is None else f"x - ({hi})", f"x - {cut}"),
        (f"x + max(1, {cut})", None if hi is None else f"x + ({hi})"),
    ]


def sweep(out):
    """Dynamic orthogonal range fold. A leaf holds contributions from earlier rows."""
    plan = out.plan
    op = plan.reduce
    left = 1 if plan.measure == "absolute" else affine(plan)[0]
    if op == "shortest":
        zero, merger, item, apply, start = "-1", "max", "j", "min(answer, j - hit)", "len(xs) + 1"
    elif op == "longest":
        zero, merger, item, apply, start = "len(xs) + 1", "min", "j", "max(answer, j - hit)", "0"
    elif op == "gap_total":
        zero, merger, item, apply, start = (
            "(0, 0)",
            "combine",
            "(1, j)",
            "answer + j * hit[0] - hit[1]",
            "0",
        )
        out.add("""
            def combine(u,v):
                return (u[0] + v[0], u[1] + v[1])
        """)
    else:
        zero, merger, item, apply, start = "0", "combine", "1", "answer + hit", "0"
        out.add("""
            def combine(u,v):
                return u + v
        """)
    out.add(f"""
        from bisect import bisect_left, bisect_right
        keys = sorted(set({scale(left, "t")} for t in xs))
        w = len(keys)
    """)
    if op in RANK:
        out.add("def count(probe):")
        out.level += 1
    out.add(f"""
        nil = {zero}
        tree = [nil] * (2 * w)
        answer = {start}
        for j,x in enumerate(xs):
            hit = nil
    """)
    out.level += 1
    for lo, hi in bands(plan):
        begin = f"bisect_left(keys, {lo})" if lo else "0"
        end = f"bisect_right(keys, {hi})" if hi else "w"
        out.add(f"""
            first = w + ({begin})
            last = w + ({end})
            while first < last:
                if first & 1:
                    hit = {merger}(hit, tree[first])
                    first += 1
                if last & 1:
                    last -= 1
                    hit = {merger}(hit, tree[last])
                first //= 2
                last //= 2
        """)
    out.add(f"""
        if hit != nil:
            answer = {apply}
        pos = w + bisect_left(keys, {scale(left, "x")})
        tree[pos] = {merger}(tree[pos], {item})
        while pos > 1:
            pos //= 2
            tree[pos] = {merger}(tree[pos * 2],tree[pos * 2 + 1])
    """)
    out.level -= 1
    if op in RANK:
        out.add("return answer")
        out.level -= 1
    elif op in ("shortest", "longest"):
        out.result(f"answer if 0 < answer <= len(xs) else {plan.empty}")
    else:
        out.result("answer")


def select_rank(out):
    plan = out.plan
    l, r = affine(plan)
    if plan.measure in ("absolute", "add"):
        # Symmetric relations are invariant under permutations of the rows.
        out.add("xs.sort()")
        if plan.measure == "absolute":
            out.add("""
                def count(probe):
                    answer = first = 0
                    for j in range(len(xs)):
                        while first < j and xs[j] - xs[first] > probe:
                            first += 1
                        answer += j - first
                    return answer
            """)
        else:
            out.add("""
                def count(probe):
                    answer = 0
                    end = len(xs)
                    for j in range(len(xs)):
                        while end > 0 and xs[j] + xs[end-1] > probe:
                            end -= 1
                        answer += min(j, end)
                    return answer
            """)
    else:
        sweep(out)
    target = "b" if plan.reduce == "small" else "len(xs) * (len(xs) - 1) // 2 - b + 1"
    out.add(f"""
        rank = {target}
        bound = {abs(l) + abs(r)} * max(abs(min(xs)), abs(max(xs)))
        lo = -bound
        hi = bound
        while lo < hi:
            mid = (lo + hi) // 2
            if count(mid) >= rank:
                hi = mid
            else:
                lo = mid + 1
    """)
    out.result("lo")


def ownership(out):
    """Each nonempty interval is owned by its rightmost extremal coordinate."""
    plan = out.plan
    out.add("answer = 0")
    polarity = {"minimum": (-1,), "maximum": (1,), "spread": (1, -1)}
    for sign in polarity[plan.measure]:
        test = ">=" if sign < 0 else "<="
        update = {
            "total": "a[m] * left * right",
            "weighted": "a[m] * left * right * (left + right) // 2",
            "peak": "a[m] * (left + right - 1)",
        }[plan.reduce]
        if plan.measure == "spread" and sign < 0:
            update = f"-({update})"
        step = f"max(answer, {update})" if plan.reduce == "peak" else f"answer + ({update})"
        out.add(f"""
            stack = []
            for j in range(len(a)+1):
                while stack and (j == len(a) or a[stack[-1]] {test} a[j]):
                    m = stack.pop()
                    left = m - (stack[-1] if stack else -1)
                    right = j - m
                    answer = {step}
                stack.append(j)
        """)
    out.result("answer")


def frontier(out):
    """Best chain under a predecessor order. Counts form a second, additive field."""
    plan = out.plan
    orient = -1 if plan.where in ("negative", "nonpositive") else 1
    search = "bisect_left" if plan.where in ("positive", "negative") else "bisect_right"
    if plan.view == "schedule":
        score = {"width": "v-u", "unit": "1", "value": "w"}[plan.measure]
        rows = f"sorted((v, u, {score}) for u, v, w in a)"
    else:
        point = scale(orient, "x")
        rows = f"[({point}, {point}, {'x' if plan.measure == 'value' else '1'}) for x in a]"
    plus = "u[1] + v[1]"
    if plan.mod:
        plus = f"({plus}) % {plan.mod}"
    out.add(f"""
        from bisect import bisect_left, bisect_right
        rows = {rows}
        keys = sorted(set(row[0] for row in rows))
        size = len(keys)
        tree = [None] * (size+1)
        def combine(u, v):
            if u is None:
                return v
            if v is None:
                return u
            if u[0] != v[0]:
                return max(u, v)
            return (u[0], {plus})
        best = (0, 1)
        for right, left, weight in rows:
            end = {search}(keys, left)
            prev = (0, 1)
            while end:
                prev = combine(prev, tree[end])
                end -= end & -end
            current = (prev[0] + weight, prev[1])
            best = combine(best, current)
            pos = bisect_left(keys, right) + 1
            while pos <= size:
                tree[pos] = combine(tree[pos], current)
                pos += pos & -pos
    """)
    out.result("best[1]" if plan.reduce == "ways" else "best[0]")


def lower(plan: Relation):
    if not isinstance(plan, Relation):
        raise TypeError("typed relation required")
    out = Block(plan)
    if plan.view in ("chain", "schedule"):
        frontier(out)
    elif plan.view == "span" and plan.measure in SCANS[1:]:
        ownership(out)
    else:
        if plan.view == "span":
            out.add("""
                xs = [0]
                for t in a:
                    xs.append(xs[-1] + t)
            """)
        else:
            out.add("xs = list(a)")
        if plan.reduce in RANK:
            select_rank(out)
        elif plan.measure != "absolute" and plan.reduce == "shortest" and None in limits(plan):
            shortest(out)
        else:
            sweep(out)
    return out.render()
