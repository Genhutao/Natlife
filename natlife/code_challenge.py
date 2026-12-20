"""Local Python pass@1 diagnostic. Never run model submissions on the host."""

import argparse
import ast
import json
import re
from pathlib import Path

from .batch_decode import chat_many, client_for
from .continual import digest
from .python_practice import SYSTEM

TASKS = [
    "给定非空有正负数的整数数组 a 和正整数 k，求元素和至少为 k 的最短非空连续子数组长度。不存在返回 -1。要求 O(n)。",
    "给定可能有重复值的整数数组 a，统计使 i<j 且 a[i]>2*a[j] 的下标对数。要求 O(n log n)。",
    "给定非负整数数组 a 表示相邻宽度为 1 的柱高。求柱形图中能放入的最大矩形面积。要求 O(n)。",
    "给定非空字符串 s 和非空字符串 t，返回 s 中包含 t 所有字符及其重复次数的最短连续子串，长度相同取最靠左的，没有则返回空串。要求线性时间。",
    "给定字符串 s 和模式 p，问能否完全匹配。点号匹配任意字符，星号表示前一个元素重复零次或多次。模式合法，不能使用正则库。",
    "给定非负数组 a 和整数 k，1<=k<=len(a)。将 a 分为恰好 k 个非空连续段，最小化各段元素和的最大值，返回这个值。要求亚二次。",
    "给定字符串 s 和列表 words，单词均非空且等长，可重复，返回 s 中拼接所有单词各一次的子串起点升序列表，顺序任意，不得枚举排列。",
    "给定二维非负整数矩阵 h，四周边界漏水，格子四邻接，求暴雨后能积的水量总和。要求接近线性时间。",
    "给定数组 a 和正整数 k，最多进行 k 笔股票交易，一次只能持有一股，不得做空，返回最大利润，要求 O(n*k) 或更快。",
    "给定非空整数数组 a 和上下界 lo,hi，返回和位于闭区间 [lo,hi] 的非空连续子数组数。要求 O(n log n)。",
]


def prompt(t):
    return "请用 Python 3 实现函数 solve，按题目变量顺序传参，只输出完整代码。" + t


def parse(answer):
    m = re.search(r"\x60{3}(?:python|py)?\s*\n(.*?)\x60{3}", answer, re.S | re.I)
    code = m[1] if m else answer.strip()
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return "syntax"
    if not any(isinstance(n, ast.FunctionDef) and n.name == "solve" for n in tree.body):
        return "missing"
    return "requires_judge"


def run(path, limit=512):
    questions = [prompt(t) for t in TASKS]
    c = client_for(path, 4)
    wrapper = [dict(role="system", content=SYSTEM)] if path.stem.startswith("python") else []
    answers = chat_many(
        c, [[*wrapper, dict(role="user", content=q)] for q in questions], limit, batch_size=5
    )
    cases = [dict(question=q, answer=a, parse=parse(a)) for q, a in zip(questions, answers, strict=True)]
    upper = sum(x["parse"] == "requires_judge" for x in cases)
    report = dict(
        sha256=digest(path),
        adapter=path.name,
        limit=limit,
        cases=cases,
        pass_upper_bound=upper / len(cases),
        audit=c.fw.finish_audit(),
    )
    Path("natlife/results/code_" + path.stem + ".json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8"
    )
    print([x["parse"] for x in cases], upper)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("adapter", type=Path)
    run(p.parse_args().adapter)
