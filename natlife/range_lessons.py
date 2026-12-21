"""中文序列与区间练习。答案文本只作数据，样例结果由独立的小规模算法计算。"""

from __future__ import annotations

from collections import Counter
from functools import lru_cache, partial
from random import Random
from textwrap import dedent, indent
from typing import Callable, Iterable, Iterator, NamedTuple


class _Lesson(NamedTuple):
    family: str
    source: str
    prompts: tuple[str, ...]
    inputs: Callable[[Random], Iterable[list]]
    answer: Callable[..., int | list[int]]


def _solve(args: str, body: str, **blocks: str) -> str:
    """Insert whole statement blocks at the indentation of their @name line."""
    lines = []
    for line in dedent(body).strip("\n").splitlines():
        marker = line.lstrip()
        if marker.startswith("@"):
            block = dedent(blocks[marker[1:]]).strip("\n")
            if block:
                lines.append(indent(block, line[:-len(marker)]))
        else:
            lines.append(line)
    return f"def solve({args}):\n" + indent("\n".join(lines), "    ")


def _vectors(rng):
    for nums in (
        [], [0], [-3], [2, 2, 2, 2], [0, 1, 2, 3], [3, 2, 1, 0],
        [-2, 1, -2, 1, -2], [4, 4, 1, 4, 0], [0, 0, 0],
        [-4, -2, -3, -1], [3, 1, 3, 2, 0, 2], [1, -1, 0, 1, -1],
    ):
        yield [nums]
    for _ in range(6):
        yield [[rng.randint(-4, 4) for _ in range(rng.randint(3, 8))]]


def _parameterized(choices, lo, hi, rng):
    for i, (nums,) in enumerate(_vectors(rng)):
        yield [nums, choices[i] if i < len(choices) else rng.randint(lo, hi)]


def _window_answer(high, mode, nums, k):
    results = []
    for start in range(len(nums) - k + 1):
        part = nums[start:start + k]
        best = max(part) if high else min(part)
        if mode == "unique":
            if part[0] == best and part.count(best) == 1:
                results.append(start)
        elif mode == "first":
            results.append(start + part.index(best))
        elif mode == "last":
            results.append(start + k - 1 - part[::-1].index(best))
        elif mode == "gap":
            results.append(abs(best - part[-1]))
        else:
            results.append(best)
    return sum(results) if mode == "total" else results


def _windows():
    inputs = partial(_parameterized, (1, 1, 2, 3, 4, 1, 3, 4, 2, 5, 3, 2), 1, 6)
    for high, extreme, relation in ((True, "最大", "大于"), (False, "最小", "小于")):
        for mode, task, action in (
            ("value", f"按段返回{extreme}值列表", "result.append(nums[q[0]])"),
            ("first", f"列出每段{extreme}值第一次出现的原列表下标", "result.append(q[0])"),
            ("last", f"列出每段{extreme}值最后一次出现的原列表下标", "result.append(q[0])"),
            ("gap", f"返回各段末项与本段{extreme}值之差的绝对值列表",
             "result.append(abs(x - nums[q[0]]))"),
            ("unique", f"只列出首项严格{relation}段内其余所有项的段起点下标，单项段也符合",
             "if q[0] == start:\n    result.append(start)"),
            ("total", f"把各段的{extreme}值相加，返回这个整数", "result += nums[q[0]]"),
        ):
            cmp = "<" if high else ">"
            if mode in ("last", "unique"):
                cmp += "="
            init = "0" if mode == "total" else "[]"
            src = _solve("nums, k", f"""
                from collections import deque
                q = deque()
                result = {init}
                for i, x in enumerate(nums):
                    start = i - k + 1
                    if q and q[0] < start:
                        q.popleft()
                    while q and nums[q[-1]] {cmp} x:
                        q.pop()
                    q.append(i)
                    if start >= 0:
                        @action
                return result
            """, action=action)
            note = f"下标从0起，没有完整段时返回{init}。"
            prompts = (
                f"依次给定整数列表 nums 和正整数 k。按起点从左到右查看所有长度为 k 的连续段，{task}。{note}",
                f"温度读数保存在整数列表 nums，接着传入正整数 k。每连续 k 次读数算一段，相邻段起点相差1。请按时间顺序处理，{task}。{note}",
                f"两个参数分别是整数数组 nums、正整数 k。从首项起每次向右移一格，取满 k 项再统计。要求{task}。{note}",
                f"输入顺序为整数列表 nums、正整数 k。将每一项依次当作起点，连同起点取连续 k 项，不足就跳过。请{task}。{note}",
                f"按顺序输入每日收支列表 nums（整数）和天数 k（正整数），取所有连续 k 天的记录，允许重叠。按日期先后{task}。{note}",
            )
            yield _Lesson("range_window", src, prompts, inputs, partial(_window_answer, high, mode))


def _neighbor_answer(left, higher, mode, nums):
    result = []
    for i, x in enumerate(nums):
        side = range(i) if left else range(i + 1, len(nums))
        valid = [j for j in side if (nums[j] > x if higher else nums[j] < x)]
        nearest = min(valid, key=lambda j: abs(i - j), default=-1)
        if mode == "index":
            result.append(nearest)
        elif mode == "distance":
            result.append(abs(i - nearest) if valid else 0)
        else:
            result.append(abs(i - nearest) if valid else len(side) + 1)
    return result


def _neighbors():
    for left, side in ((True, "左"), (False, "右")):
        order = "range(len(nums))" if left else "range(len(nums) - 1, -1, -1)"
        distance = "i - st[-1]" if left else "st[-1] - i"
        remaining = "i + 1" if left else "len(nums) - i"
        for higher, relation, allowed, pop in (
            (True, "大于", "不大于", "<="), (False, "小于", "不小于", ">=")
        ):
            match = f"向{side}找离当前项最近且严格{relation}它的项"
            for mode, task, expr in (
                ("index", f"{match}，记录该项在原列表中的下标（从0起），没找到记-1",
                 "st[-1] if st else -1"),
                ("distance", f"{match}，记录两者的下标距离，没找到记0",
                 f"{distance} if st else 0"),
                ("span", f"从当前项开始向{side}连续取值，要求每项都{allowed}起始值，记录最多能取几项，含当前项",
                 f"{distance} if st else {remaining}"),
            ):
                src = _solve("nums", f"""
                    result = [0] * len(nums)
                    st = []
                    for i in {order}:
                        while st and nums[st[-1]] {pop} nums[i]:
                            st.pop()
                        result[i] = {expr}
                        st.append(i)
                    return result
                """)
                prompts = (
                    f"给定整数列表 nums。对每一项，{task}。按原序返回记录列表。",
                    f"一排测量点的整数读数从左到右放在 nums。请逐点处理，{task}。输出与 nums 一一对应的整数列表。",
                    f"输入只有整数数组 nums，最左是第一项。把每个位置都当作一次查询的起点，{task}。所有结果依原位置组成列表返回。",
                    f"帮我给整数序列 nums 的各项做标注。规则为{task}。请输出按原顺序排好的标注列表，空输入返回空列表。",
                    f"沿街各站的整数海拔按从左到右的顺序存入列表 nums。每个站都要这样计算一次，{task}。按站点原序返回整数列表。",
                )
                yield _Lesson("range_neighbors", src, prompts, _vectors,
                              partial(_neighbor_answer, left, higher, mode))


def _summarize(ranges, mode, n):
    """The reference uses inclusive endpoints and considers nonempty ranges only."""
    if mode == "count":
        return len(ranges)
    lengths = [r - l + 1 for l, r in ranges]
    if mode == "longest":
        return max(lengths, default=0)
    if mode == "shortest":
        return min(lengths, default=0)
    if mode == "bounds":
        return list(min(ranges, key=lambda p: (p[0] - p[1], p[0]))) if ranges else []
    result = [0] * n
    for l, r in ranges:
        if mode == "suffix":
            result[r] = max(result[r], r - l + 1)
        elif mode == "ending":
            result[r] += 1
    return result


def _frequency_answer(metric, mode, nums, k):
    valid = []
    for l in range(len(nums)):
        for r in range(l, len(nums)):
            counts = Counter(nums[l:r + 1])
            if metric == "distinct":
                score = len(counts)
            elif metric == "repeat":
                score = sum(c - 1 for c in counts.values())
            else:
                score = max(counts.values())
            if score <= k:
                valid.append((l, r))
    return _summarize(valid, mode, len(nums))


def _frequencies():
    inputs = partial(_parameterized, (0, 0, 1, 2, 0, 6, 2, 1, 0, 3, 2, 1), 0, 4)
    for metric, condition, excess in (
        ("distinct", "段内至多有 k 种不同的值", "len(freq) > k"),
        ("repeat", "段内每种值只保留一份时，合计需要删除的项数不超过 k",
         "right - left + 1 - len(freq) > k"),
        ("limit", "段内任意一个值的出现次数都不超过 k", "freq.get(x, 0) > k"),
    ):
        for mode, task, init, update in (
            ("longest", "返回合格段的最大长度，没有则返回0", "0",
             "result = max(result, right - left + 1)"),
            ("count", "返回合格段的总数，不同位置分开计数", "0",
             "result += right - left + 1"),
            ("suffix", "按原序列出以各位置结尾的合格段的最大长度，不存在记0", "[]",
             "result.append(right - left + 1)"),
            ("bounds", "返回最长合格段的起止下标列表，含两端且从0编号，同长选最靠左的，无解返回[]",
             "[]", """
                if left <= right and (not result or right - left > result[1] - result[0]):
                    result = [left, right]
             """),
        ):
            src = _solve("nums, k", f"""
                result = {init}
                freq = {{}}
                left = 0
                for right, x in enumerate(nums):
                    freq[x] = freq.get(x, 0) + 1
                    while {excess}:
                        old = nums[left]
                        freq[old] -= 1
                        if freq[old] == 0:
                            del freq[old]
                        left += 1
                    @update
                return result
            """, update=update)
            prompts = (
                f"按顺序给出整数列表 nums 和非负整数 k。非空连续段合格的条件是{condition}。请{task}。",
                f"订单类别按时间存成整数列表 nums，第二个输入是非负整数 k。从记录中截取一段连续且非空的订单，若{condition}就算合格。请{task}。",
                f"参数依次为整数数组 nums、非负整数 k。考察所有至少含一项的连续段，允许重叠。仅当{condition}时合格。要求{task}。",
                f"我想在整数列表 nums 中找满足限制的非空连续片段，限制参数 k 是第二个输入，取非负整数。规定{condition}即为合格。请{task}。",
                f"从左到右排列的样本编号是整数列表 nums，另传一个非负整数 k。对任意连续的一段样本，至少要有一个样本且{condition}才合格。请{task}。",
            )
            yield _Lesson("range_frequency", src, prompts, inputs,
                          partial(_frequency_answer, metric, mode))


def _prefix_answer(metric, mode, nums, k):
    valid = []
    for l in range(len(nums)):
        for r in range(l, len(nums)):
            part = nums[l:r + 1]
            if metric == "sum":
                value = sum(part)
            elif metric == "odd":
                value = sum(x % 2 != 0 for x in part)
            else:
                value = sum(x > 0 for x in part) - sum(x < 0 for x in part)
            if value == k:
                valid.append((l, r))
    return _summarize(valid, mode, len(nums))


def _prefixes():
    for metric, quantity, delta in (
        ("sum", "元素之和", "x"),
        ("odd", "奇数的个数", "x % 2"),
        ("balance", "正数个数减去负数个数所得的差", "(x > 0) - (x < 0)"),
    ):
        if metric == "odd":
            inputs = partial(_parameterized, (0, 0, 1, 2, 3, 3, 1, 1, 0, 1, 8, 0), 0, 4)
            kind = "非负整数"
        else:
            inputs = partial(_parameterized, (0, 0, -1, 2, 3, 3, -2, 1, 0, -3, 8, 0), -3, 3)
            kind = "整数"
        for mode, task in (
            ("longest", "返回满足条件的段的最大长度，没有则返回0"),
            ("shortest", "返回满足条件的段的最小长度，没有则返回0"),
            ("count", "返回满足条件的段数，起点或终点不同就分别计数"),
            ("ending", "逐位置统计以该项结尾且满足条件的段数，按原序返回计数列表"),
        ):
            if mode in ("count", "ending"):
                init = "0" if mode == "count" else "[]"
                action = "result += count" if mode == "count" else "result.append(count)"
                src = _solve("nums, k", f"""
                    result = {init}
                    seen = {{0: 1}}
                    total = 0
                    for x in nums:
                        total += {delta}
                        count = seen.get(total - k, 0)
                        {action}
                        seen[total] = seen.get(total, 0) + 1
                    return result
                """)
            else:
                if mode == "longest":
                    choose = "max(best, size)"
                    remember = "position.setdefault(total, end)"
                else:
                    choose = "min(best, size) if best else size"
                    remember = "position[total] = end"
                src = _solve("nums, k", f"""
                    best = 0
                    position = {{0: 0}}
                    total = 0
                    for end, x in enumerate(nums, 1):
                        total += {delta}
                        if total - k in position:
                            size = end - position[total - k]
                            best = {choose}
                        {remember}
                    return best
                """)
            prompts = (
                f"依次给定整数列表 nums、{kind} k。只考虑非空连续段，条件为段内{quantity}恰好等于 k。请{task}。",
                f"输入为整数数组 nums 和{kind}目标值 k，顺序如上。把每一段连续且至少含一项的数据单独检查，要求{quantity}为 k。请{task}。",
                f"我有一串按日期排列的整数记录 nums，另有一个{kind} k。希望圈出连续若干天，至少一天，且这些天的{quantity}刚好是 k。请{task}。",
                f"请{task}。参数顺序是整数列表 nums、{kind} k。这里的段取自 nums 的相邻位置，长度至少为1，判断条件是段内{quantity}等于 k。",
                f"从整数序列 nums 中选非空连续片段，片段之间允许重叠。第二个参数是{kind} k。若片段的{quantity}等于 k 就满足要求，请{task}。",
            )
            yield _Lesson("range_prefix", src, prompts, inputs,
                          partial(_prefix_answer, metric, mode))


def _edit_inputs(rng):
    yield [[], []]
    yield [[2], []]
    yield [[0], [[1, 0, 0]]]
    yield [[1], [[0, 0, -1], [1, 0, 0], [0, 0, 0], [1, 0, 0]]]
    yield [[-2, 0], [[0, 0, 1], [0, 1, 0]]]
    yield [[-3, 4, 0], [[1, 0, 2], [0, 2, -5], [1, 1, 2], [1, 0, 0]]]
    yield [[3, 3, 3, 3], [[0, 1, 3], [1, 0, 1], [0, 1, -6], [1, 1, 3]]]
    yield [[0, -1, 2, -3], [[1, 0, 3], [0, 0, 5], [1, 0, 3], [1, 0, 3]]]
    yield [[1, -1], [[0, 1, 1], [1, 0, 1], [0, 0, 0], [1, 0, 1]]]
    for _ in range(8):
        n = rng.randint(2, 7)
        nums = [rng.randint(-4, 4) for _ in range(n)]
        ops = []
        for t in range(7):
            i = rng.randrange(n)
            if t in (0, 2, 3, 5):
                ops.append([0, i, rng.randint(-4, 4)])
            else:
                ops.append([1, i, rng.randrange(i, n)])
        ops.append([1, 0, n - 1])
        yield [nums, ops]


def _edit_answer(add, metric, nums, ops):
    items = nums.copy()
    result = []
    for op, i, v in ops:
        if op == 0:
            items[i] = items[i] + v if add else v
            continue
        part = items[i:v + 1]
        if metric == "sum":
            result.append(sum(part))
        elif metric == "absolute":
            result.append(sum(map(abs, part)))
        elif metric == "square":
            result.append(sum(x ** 2 for x in part))
        elif metric == "positive":
            result.append(sum(x > 0 for x in part))
        elif metric == "odd":
            result.append(sum(x % 2 != 0 for x in part))
        else:
            result.append(part.count(0))
    return result


def _edits():
    for add, change, new_value in (
        (True, "给下标 i 的值加上 x", "values[i] + x"),
        (False, "把下标 i 的值改为 x", "x"),
    ):
        for metric, quantity, term in (
            ("sum", "元素总和", "v"),
            ("absolute", "各元素的绝对值之和", "abs(v)"),
            ("square", "各元素的平方和", "v * v"),
            ("positive", "正数的个数", "int(v > 0)"),
            ("odd", "奇数的个数", "v % 2"),
            ("zero", "数值为零的项数", "int(v == 0)"),
        ):
            src = _solve("nums, ops", f"""
                n = len(nums)
                values = nums.copy()
                tree = [0] * (n + 1)

                def score(v):
                    return {term}

                def update(i, delta):
                    i += 1
                    while i <= n:
                        tree[i] += delta
                        i += i & -i

                def prefix(i):
                    s = 0
                    while i:
                        s += tree[i]
                        i -= i & -i
                    return s

                for i, v in enumerate(values):
                    update(i, score(v))
                result = []
                for kind, i, x in ops:
                    if kind == 0:
                        new = {new_value}
                        update(i, score(new) - score(values[i]))
                        values[i] = new
                    else:
                        result.append(prefix(x + 1) - prefix(i))
                return result
            """)
            rule = f"[0,i,x]表示{change}，[1,l,r]查询当前闭区间[l,r]内{quantity}。"
            prompts = (
                f"参数依次是整数列表 nums 和操作列表 ops。按给定顺序执行，{rule}下标从0起且区间合法。按查询顺序返回答案列表。",
                f"有一行整数 nums，随后是操作记录 ops。各条记录按时间排列，{rule}位置从0编号，保证操作有效。请收集每次查询结果，按时间顺序组成列表。",
                f"输入顺序为初始整数数组 nums、指令列表 ops，所有下标合法并从0计。{rule}先前的修改会保留，请返回各次查询的结果列表，顺序不变。",
                f"我想重放对一组数据的修改与查询。先传整数列表 nums，再传按执行顺序排好的 ops。{rule}下标从0起，范围合法。只把查询结果依次放入返回列表。",
                f"给定整数序列 nums 和随后的操作序列 ops，每步接着上一步的状态执行。{rule}区间与下标均有效，位置从0起算。输出按出现顺序记录的查询答案列表，无查询则为空。",
            )
            yield _Lesson("range_fenwick", src, prompts, _edit_inputs,
                          partial(_edit_answer, add, metric))


def _pair_answer(relation, multiplier, per_item, nums):
    counts = []
    for i, x in enumerate(nums):
        count = 0
        for y in nums[i + 1:]:
            z = y * multiplier
            if {"<": x < z, "<=": x <= z, ">": x > z, ">=": x >= z}[relation]:
                count += 1
        counts.append(count)
    return counts if per_item else sum(counts)


def _pairs():
    for relation, wording, factor in (
        (">", "严格大于", 1), (">=", "大于或等于", 1),
        ("<", "严格小于", 1), ("<=", "小于或等于", 1),
        (">", "严格大于", 2), ("<", "严格小于", 2),
    ):
        merge = "<=" if relation.startswith(">") else ">="
        rhs = "nums[b[p]]" if factor == 1 else "2 * nums[b[p]]"
        comparison = f"前项{wording}后项" + ("的两倍" if factor == 2 else "")
        for per_item in (False, True):
            if per_item:
                task = "统计每个位置作为前项时有多少种配对，按原序返回整数列表"
                output = "counts"
            else:
                task = "返回符合要求的位置对总数"
                output = "sum(counts)"
            src = _solve("nums", f"""
                counts = [0] * len(nums)

                def sort(ids):
                    if len(ids) < 2:
                        return ids
                    mid = len(ids) // 2
                    a = sort(ids[:mid])
                    b = sort(ids[mid:])
                    p = 0
                    for i in a:
                        while p < len(b) and nums[i] {relation} {rhs}:
                            p += 1
                        counts[i] += p
                    merged = []
                    i = j = 0
                    while i < len(a) and j < len(b):
                        if nums[a[i]] {merge} nums[b[j]]:
                            merged.append(a[i])
                            i += 1
                        else:
                            merged.append(b[j])
                            j += 1
                    return merged + a[i:] + b[j:]

                sort(list(range(len(nums))))
                return {output}
            """)
            prompts = (
                f"给定整数列表 nums，从中任选两个不同位置，按原先后顺序配对。要求{comparison}。请{task}。",
                f"整数数组 nums 记录每日读数。任意挑两天，可不相邻。若{comparison}，这两个日期就能配成一对。请{task}。",
                f"输入只有整数序列 nums。对所有下标 i 小于 j 的位置对，检查是否{comparison}。按位置区分相同的数，{task}。",
                f"请{task}。输入为整数列表 nums。配对规则是从左到右任选两项，不限间隔，且{comparison}。不同下标分别计算。",
                f"把整数列表 nums 中每一项和它后面的每一项分别比较。只有{comparison}才算一次有效配对。请{task}，同值出现在不同位置时分开算。",
            )
            yield _Lesson("range_merge", src, prompts, _vectors,
                          partial(_pair_answer, relation, factor, per_item))


def _event_inputs(rng):
    yield [[], []]
    yield [[], [2, 0, -2]]
    yield [[[0, 1, 3]], []]
    yield [[[0, 1, -4]], [-1, 0, 1, 2]]
    yield [[[-3, 1, 0]], [1, -3, 0, -1, 0]]
    yield [[[1, 3, 2], [3, 5, 4]], [5, 0, 1, 3, 4, 3]]
    yield [[[0, 3, 5], [0, 3, 5], [0, 3, -1]], [0, 2, 3, 4]]
    yield [[[2, 5, 1], [-3, 6, 4], [1, 3, -5]], [3, 1, -3, 2, 5, 6]]
    for _ in range(8):
        spans = []
        for _ in range(rng.randint(2, 6)):
            l = rng.randint(-5, 2)
            spans.append([l, rng.randint(l + 1, 6), rng.randint(-4, 5)])
        points = [rng.randint(-6, 7) for _ in range(4)] + spans[0][:2]
        yield [spans, points]


def _event_answer(left_closed, right_closed, mode, spans, points):
    result = []
    for x in points:
        total = 0
        for l, r, weight in spans:
            if (l < x or (left_closed and x == l)) and (x < r or (right_closed and x == r)):
                if mode == "count":
                    total += 1
                elif mode == "weight":
                    total += weight
                else:
                    total += r - l
        result.append(total)
    return result


def _events():
    for left_closed, right_closed, rule in (
        (True, True, "l≤x≤r"), (True, False, "l≤x<r"),
        (False, True, "l<x≤r"), (False, False, "l<x<r"),
    ):
        start = "<=" if left_closed else "<"
        end = "<" if right_closed else "<="
        for mode, task, field in (
            ("count", "符合条件的记录条数", "1"),
            ("weight", "符合条件的记录的权重 w 之和", "w"),
            ("duration", "符合条件的各条记录的跨度（r−l）之和", "r - l"),
        ):
            src = _solve("spans, points", f"""
                starts = sorted((l, {field}) for l, r, w in spans)
                ends = sorted((r, {field}) for l, r, w in spans)
                result = [0] * len(points)
                i = j = total = 0
                for pos, x in sorted(enumerate(points), key=lambda item: item[1]):
                    while i < len(starts) and starts[i][0] {start} x:
                        total += starts[i][1]
                        i += 1
                    while j < len(ends) and ends[j][0] {end} x:
                        total -= ends[j][1]
                        j += 1
                    result[pos] = total
                return result
            """)
            prompts = (
                f"依次传入记录列表 spans 和整数点列表 points。每条记录是整数三元组[l,r,w]，l<r。对每个点 x，以{rule}为条件，求{task}。按点的输入顺序返回列表。",
                f"活动记录 spans 中每条用三个整数[l,r,w]表示，l<r，w为权重。再给一串整数时刻 points。时刻 x 只计入满足{rule}的记录，请依次返回各时刻{task}，结果为列表。",
                f"参数顺序是 spans、points，分别为整数记录[l,r,w]的列表（l<r）和整数查询值列表。每个查询 x 只选{rule}的记录，重复记录各算一次。请按查询原序列出{task}。",
                f"先给若干条带权区间记录 spans，每条为整数列表[l,r,w]，保证 l<r。再给整数列表 points。对其中每个 x，符合条件指{rule}。请将各点{task}依原序组成列表返回。",
                f"我需要按查询顺序得到一个整数列表。输入为记录列表 spans、查询点列表 points。记录含三个整数[l,r,w]，l<r。对整数点 x，筛选满足{rule}的记录，然后统计{task}，无匹配记0。",
            )
            yield _Lesson("range_offline", src, prompts, _event_inputs,
                          partial(_event_answer, left_closed, right_closed, mode))


def _subsequence_answer(inc, strict, mode, nums):
    best = [0] * len(nums)
    for mask in range(1, 1 << len(nums)):
        ids = [i for i in range(len(nums)) if mask & (1 << i)]
        differences = [nums[j] - nums[i] for i, j in zip(ids, ids[1:])]
        if not inc:
            differences = [-d for d in differences]
        if all(d > 0 if strict else d >= 0 for d in differences):
            best[ids[-1]] = max(best[ids[-1]], len(ids))
    if mode == "ending":
        return best
    length = max(best, default=0)
    return length if mode == "length" else len(nums) - length


def _subsequences():
    for inc, strict, rule in (
        (True, True, "后一项严格大于前一项"),
        (True, False, "后一项不小于前一项"),
        (False, True, "后一项严格小于前一项"),
        (False, False, "后一项不大于前一项"),
    ):
        search = "bisect_left" if strict else "bisect_right"
        key = "x" if inc else "-x"
        for mode, task, output in (
            ("length", "返回最多能保留的项数", "len(tails)"),
            ("delete", "返回至少需要删除的项数", "len(nums) - len(tails)"),
            ("ending", "分别以每个位置为最后保留项，求最多能保留几项，按原位置返回整数列表",
             "result"),
        ):
            src = _solve("nums", f"""
                from bisect import {search}
                tails = []
                @init
                for x in nums:
                    value = {key}
                    pos = {search}(tails, value)
                    if pos == len(tails):
                        tails.append(value)
                    else:
                        tails[pos] = value
                    @record
                return {output}
            """, init="result = []" if mode == "ending" else "",
                         record="result.append(pos + 1)" if mode == "ending" else "")
            note = "空输入返回空列表。" if mode == "ending" else "空输入返回0。"
            prompts = (
                f"给定整数列表 nums，可以删去任意项，剩余项的顺序不能变。要求剩下的任意相邻两项中{rule}。请{task}。{note}",
                f"依次读到一串整数 nums。每一项可选留或舍弃，不许交换位置。最终选中的值每相邻两项都要满足{rule}。请{task}。{note}",
                f"我在整理按时间排列的整数记录 nums。允许跳过一些记录，保留的记录不必连续，先后次序不变。若相邻保留项满足{rule}，请{task}。{note}",
                f"请{task}。输入是整数列表 nums。只允许删除元素，可以一项都不删。保留下来的序列中任意相邻两项都必须满足{rule}。{note}",
                f"把整数数组 nums 的一部分位置按原顺序选出来，也可全选。选出的相邻两项要求{rule}，原下标可以不连续。目标是{task}。{note}",
            )
            yield _Lesson("range_subsequence", src, prompts, _vectors,
                          partial(_subsequence_answer, inc, strict, mode))


def _lookup_inputs(rng):
    yield [[], []]
    yield [[], [[0, 0], [-1, 1]]]
    yield [[1], []]
    yield [[0], [[0, 0], [-2, -1], [1, 2]]]
    yield [[-2, -2, -2], [[-2, -2], [-5, 0], [-1, 1]]]
    yield [[1, 1, 3, 4, 4], [[1, 4], [1, 3], [4, 4], [2, 2]]]
    yield [[-5, -2, 2, 5], [[-3, 3], [-5, 5], [-5, 2], [0, 4]]]
    yield [[-4, -3, -1, 0], [[-5, -1], [-4, -1], [-3, 0], [-3, 0]]]
    yield [[1, 1, 1, 5, 8], [[1, 9], [1, 8], [1, 6]]]
    for _ in range(8):
        nums = sorted(rng.randint(-6, 6) for _ in range(rng.randint(3, 8)))
        queries = [sorted([rng.randint(-7, 7), rng.randint(-7, 7)]) for _ in range(5)]
        queries.append([nums[0], nums[-1]])
        yield [nums, queries]


def _lookup_answer(mode, nums, queries):
    results = []
    for l, r in queries:
        ids = [i for i, x in enumerate(nums) if l <= x <= r]
        part = [nums[i] for i in ids]
        if mode == "count":
            value = len(part)
        elif mode == "distinct":
            value = len(set(part))
        elif mode == "sum":
            value = sum(part)
        elif mode == "square":
            value = sum(x ** 2 for x in part)
        elif mode == "from_left":
            value = sum(abs(x - l) for x in part)
        elif mode == "from_right":
            value = sum(abs(x - r) for x in part)
        elif mode == "spread":
            value = max(part) - min(part) if part else 0
        elif not part:
            value = -1
        elif mode == "first":
            value = min(ids)
        elif mode == "last":
            value = max(ids)
        elif mode == "lower":
            value = part[(len(part) - 1) // 2]
        elif mode == "upper":
            value = part[len(part) // 2]
        else:
            value = min(part, key=lambda x: (abs((r - x) - (x - l)), x))
        results.append(value)
    return results


def _lookups():
    for mode, quantity, expr in (
        ("count", "命中的元素个数", "j - i"),
        ("distinct", "命中的不同数值的种数", "j - i"),
        ("sum", "命中的所有元素之和", "prefix[j] - prefix[i]"),
        ("square", "命中元素的平方和", "prefix[j] - prefix[i]"),
        ("from_left", "每个命中元素到 l 的距离之和", "prefix[j] - prefix[i] - (j - i) * l"),
        ("from_right", "每个命中元素到 r 的距离之和", "(j - i) * r - (prefix[j] - prefix[i])"),
        ("spread", "命中值中的最大值减最小值所得的差", "nums[j - 1] - nums[i] if i < j else 0"),
        ("first", "首个命中元素的原下标（从0起）", "i if i < j else -1"),
        ("last", "最后一个命中元素的原下标（从0起）", "j - 1 if i < j else -1"),
        ("lower", "命中元素的中位数（个数为偶数时取中间较小的数）",
         "nums[(i + j - 1) // 2] if i < j else -1"),
        ("upper", "命中元素的中位数（个数为偶数时取中间较大的数）",
         "nums[(i + j) // 2] if i < j else -1"),
        ("center", "离区间中点最近的命中值（并列选较小值）", ""),
    ):
        prepare = ""
        if mode == "distinct":
            prepare = "nums = sorted(set(nums))"
        elif mode in ("sum", "square", "from_left", "from_right"):
            term = "x * x" if mode == "square" else "x"
            prepare = f"""
                prefix = [0]
                for x in nums:
                    prefix.append(prefix[-1] + {term})
            """
        record = f"result.append({expr})"
        if mode == "center":
            record = """
                p = bisect_left(nums, (l + r + 1) // 2, i, j)
                nearby = nums[max(p - 1, i):min(p + 1, j)]
                result.append(min(nearby, key=lambda x: (abs(2 * x - l - r), x), default=-1))
            """
        src = _solve("nums, queries", """
            from bisect import bisect_left, bisect_right
            @prepare
            result = []
            for l, r in queries:
                i = bisect_left(nums, l)
                j = bisect_right(nums, r)
                @record
            return result
        """, prepare=prepare, record=record)
        empty = -1 if mode in ("first", "last", "lower", "upper", "center") else 0
        note = f"未命中记{empty}，按查询次序返回列表。"
        prompts = (
            f"依次给出从小到大排列、可重复的整数列表 nums 和区间列表 queries。对每个整数闭区间[l,r]（l≤r），值落在其中即命中，求{quantity}。{note}",
            f"输入为非递减整数数组 nums，随后是查询列表 queries，每项为两个整数[l,r]，l≤r。命中条件为元素值不小于 l 且不大于 r。逐条求{quantity}。{note}",
            f"一组整数读数 nums 已按升序排好，可能有相同读数。再给若干查询 queries，每条为整数列表[l,r]，l≤r。若读数在 l 和 r 之间（含端点）则命中。请计算各次{quantity}。{note}",
            f"请对每次查询计算{quantity}。两个参数依次是非递减整数列表 nums 和查询列表 queries。每次用整数[l,r]指定数值范围，l≤r。命中指值在该闭区间内。{note}",
            f"先传有序整数列表 nums（由小到大，允许重复），后传查询列表 queries。每个查询[l,r]给出两个整数，l≤r。nums 中满足 l≤值≤r 的元素算作命中，想知道{quantity}。{note}",
        )
        yield _Lesson("range_lookup", src, prompts, _lookup_inputs, partial(_lookup_answer, mode))


@lru_cache(maxsize=1)
def _catalog() -> dict[str, _Lesson]:
    lessons = {}
    seen = set()
    for group in (_windows, _neighbors, _frequencies, _prefixes, _edits,
                  _pairs, _events, _subsequences, _lookups):
        for lesson in group():
            if lesson.source in lessons:
                raise ValueError(f"duplicate answer in {lesson.family}")
            for q in lesson.prompts:
                if q in seen:
                    raise ValueError(f"duplicate question: {q}")
                seen.add(q)
            lessons[lesson.source] = lesson
    return lessons


def samples() -> Iterator[tuple[str, str, str]]:
    """Yield question, program text, and algorithm family in stable order."""
    for lesson in _catalog().values():
        for question in lesson.prompts:
            yield question, lesson.source, lesson.family


def examples(source: str, seed=412) -> list[tuple[list, int | list[int]]]:
    """Return fresh positional arguments and reference results for one program."""
    try:
        lesson = _catalog()[source]
    except KeyError:
        raise ValueError("unknown range lesson") from None
    rng = Random(f"{seed}:{source}")
    return [(args, lesson.answer(*args)) for args in lesson.inputs(rng)]
