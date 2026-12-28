"""Separated problem, solution and hidden-test generation for code learning.

A usable example passes this pipeline: one original problem statement, two
independent implementations written without any tests, and two independent
test sets derived from the statement alone.  At least one implementation must
pass every case from both test sets in the disposable WASM judge.  The public
training pair contains the statement and that verified implementation.  Test
cases stay outside the training payload.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import re
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .wasm_judge import same

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "natlife" / "adapters" / "studio" / "usage.sqlite3"

FAMILIES = (
    "数组与双指针",
    "滑动窗口",
    "前缀和与区间",
    "二分搜索与答案判定",
    "栈与单调栈",
    "堆与优先队列",
    "动态规划与状态压缩",
    "背包与资源分配",
    "图的连通与最短路",
    "有向无环图与拓扑",
    "树遍历与祖先关系",
    "字符串与自动机",
    "区间合并与调度",
    "排序与选择",
    "分治与归并",
    "位运算与组合计数",
)
LEVELS = ("基础技巧", "中等综合", "高难组合")
SAFE_IMPORTS = {
    "bisect",
    "collections",
    "functools",
    "heapq",
    "itertools",
    "math",
    "operator",
    "queue",
    "statistics",
    "string",
}
BANNED_CALLS = {
    "open",
    "input",
    "exec",
    "eval",
    "compile",
    "__import__",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
}


@dataclass(frozen=True)
class Task:
    serial: int
    version: str
    family: str
    level: str
    seed: int
    messages: tuple[dict[str, str], ...]
    cap: int

    @property
    def uid(self) -> str:
        return hashlib.sha256(
            json.dumps(asdict(self), ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest()


def _json(text: str) -> Any:
    raw = text.strip()
    if raw.startswith("```") and raw.endswith("```"):
        raw = re.sub(r"^```(?:json|JSON)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("format") from exc


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _value(value: Any) -> None:
    if type(value) in (int, str, bool):
        return
    if type(value) is list and len(value) <= 4096:
        if all(type(item) in (int, str) for item in value):
            return
    raise ValueError("value_type")


def validate_tests(tests: Any, *, lower: int, upper: int) -> list[dict[str, Any]]:
    if not isinstance(tests, list) or not lower <= len(tests) <= upper:
        raise ValueError("test_count")
    out, seen = [], set()
    for row in tests:
        if not isinstance(row, dict) or set(row) != {"args", "expected"}:
            raise ValueError("test_shape")
        args, expected = row["args"], row["expected"]
        if not isinstance(args, list) or len(args) > 8:
            raise ValueError("args")
        marker = json.dumps(args, ensure_ascii=False, sort_keys=True)
        if marker in seen:
            raise ValueError("duplicate_test")
        seen.add(marker)
        for arg in args:
            _value(arg)
        _value(expected)
        out.append({"args": args, "expected": expected})
    if not out:
        raise ValueError("test_count")
    return out


def safe_program(source: str) -> None:
    if not isinstance(source, str) or not 40 <= len(source) <= 12000:
        raise ValueError("code_length")
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ValueError("syntax") from exc
    top = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            modules = [alias.name.split(".")[0] for alias in node.names]
            if any(name not in SAFE_IMPORTS for name in modules):
                raise ValueError("import")
            top.append("import")
        elif isinstance(node, ast.ImportFrom):
            name = (node.module or "").split(".")[0]
            if node.level or name not in SAFE_IMPORTS:
                raise ValueError("import")
            top.append("import")
        elif isinstance(node, ast.FunctionDef):
            top.append(node.name)
        else:
            raise ValueError("top_level")
    if top.count("solve") != 1:
        raise ValueError("solve")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Global, ast.Nonlocal, ast.AsyncFunctionDef, ast.AsyncFor, ast.AsyncWith)):
            raise ValueError("unsafe_construct")
        if isinstance(node, ast.Name):
            if node.id.startswith("__"):
                raise ValueError("dunder")
            if isinstance(node.ctx, ast.Load) and node.id in BANNED_CALLS:
                raise ValueError("unsafe_call")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise ValueError("dunder")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
            raise ValueError("unsafe_call")


def _signature(value: str) -> str:
    if not isinstance(value, str) or not 10 <= len(value.strip()) <= 320:
        raise ValueError("signature")
    value = value.strip()
    if not re.fullmatch(r"def\s+solve\s*\([^)]*\)\s*(?:->\s*[^\n]+)?\s*:?", value):
        raise ValueError("signature")
    return value


def form_task(serial: int, seed: int = 27138) -> Task:
    rng = random.Random((seed << 37) + serial)
    family = FAMILIES[serial % len(FAMILIES)]
    level = rng.choices(LEVELS, [1, 2, 2])[0]
    flavor = rng.choice(
        ("库存调度", "路径规划", "日志解析", "任务分配", "序列改写", "资源回收", "窗口统计", "候选筛选")
    )
    variation = rng.choice(
        ("包含重复值", "条件会互相影响", "存在多个看似合理但会漏算的边界", "要求线性或近线性复杂度", "需要先化简状态再计算")
    )
    system = (
        "你是严格的算法题作者。只输出一个合法 JSON 对象，不要 Markdown 围栏、"
        "额外说明、解法、测试数据或推理过程。"
    )
    user = (
        f"原创一道{level}的{family}算法题，场景灵感是{flavor}，并让题目{variation}。"
        "不要照抄知名竞赛或面试题，不要提题目来源。\n"
        "只返回键且仅键为 question、signature 的 JSON 对象。\n"
        "question 用自然中文完整说明输入、输出、约束、边界、返回值类型，并给出至少两个可手算例子。"
        "要求必须写成给定 Python 函数签名，不能依赖隐含惯例，不能存在多种合法解释。"
        "所有参数都是可直接传入的位置参数，禁止 stdin、stdout、文件、网络和随机数。"
        "每个参数和返回值只能是 bool、int、str 或由 int、str 组成的一维列表，不使用 float、null、dict 或嵌套列表。"
        "有效输入的结果必须唯一，题目规模要允许正确实现运行在数秒内。\n"
        "signature 形如 def solve(...) -> ...，并且 question 的正文必须逐字包含这个 signature。"
    )
    return Task(
        serial,
        "program2_problem",
        family,
        "problem_only",
        seed,
        ({"role": "system", "content": system}, {"role": "user", "content": user}),
        2600,
    )


def parse_problem(answer: str) -> dict[str, str]:
    obj = _json(answer)
    if not isinstance(obj, dict) or set(obj) != {"question", "signature"}:
        raise ValueError("shape")
    question, signature = obj["question"], _signature(obj["signature"])
    if not isinstance(question, str) or not 80 <= len(question.strip()) <= 6500:
        raise ValueError("question")
    question = question.strip()
    if _norm(signature).rstrip(":") not in _norm(question).rstrip(":"):
        raise ValueError("signature_missing")
    return {"question": question, "signature": signature}


def solution_task(
    serial: int, family: str, seed: int, question: str, signature: str, variant: int
) -> Task:
    system = (
        "你是独立算法实现者。你看不到测试数据或参考实现。只输出一个合法 JSON 对象，"
        "不要 Markdown 围栏、解释或推理过程。"
    )
    user = (
        "请按以下题面和签名写出完整、确定、可运行的 Python 3 实现。\n"
        f"题面：\n{question}\n\n签名：{signature}\n\n"
        "只返回 {\"solution\":\"完整代码\"}。顶级函数必须恰好是 solve，参数次序必须与签名一致。"
        "可以写必要 helper，只允许 bisect、collections、functools、heapq、itertools、math、"
        "operator、queue、statistics、string。禁止文件、网络、stdin、stdout、随机数、全局可变状态和顶层副作用。"
        "不得以特判返回例子代替通用算法，输入可能很大，必须处理边界与重复值。"
    )
    return Task(
        serial,
        f"program2_solution{variant}",
        family,
        "independent_solution",
        seed,
        ({"role": "system", "content": system}, {"role": "user", "content": user}),
        3072,
    )


def parse_solution(answer: str) -> dict[str, str]:
    obj = _json(answer)
    if not isinstance(obj, dict) or set(obj) != {"solution"}:
        raise ValueError("shape")
    solution = obj["solution"]
    safe_program(solution)
    return {"solution": solution.strip()}


def audit_task(
    serial: int, family: str, seed: int, question: str, signature: str, variant: int
) -> Task:
    focus = (
        "优先穷举最小规模，并检查空或单元素、重复、极值、顺序变化和状态冲突"
        if variant == 0
        else "优先构造较大但可手算的结构化压力样例，并检查不变量在前后缀、交替与临界值处是否保持"
    )
    system = (
        "你是独立测试生成器。你只能依据题面推导测试，绝不猜测某个实现。"
        "只输出合法 JSON 对象，不要 Markdown、解释或推理过程。"
    )
    user = (
        "下面是一道算法题的题面和函数签名。你看不到参考实现，也不得询问实现。\n"
        f"题面：\n{question}\n\n签名：{signature}\n\n"
        f"独立构造 12 个互不相同且简洁的有效测试，{focus}。列表尽量控制在 24 项内。"
        "只返回 {\"tests\":[{\"args\":[...],\"expected\":...},...]}。"
        "参数和返回值只能按题面规定使用 bool、int、str 或一维 int/str 列表。"
        "每个 expected 必须从题面独立算出，不得写测试说明，也不要重复测试。"
    )
    return Task(
        serial,
        f"program2_audit{variant}",
        family,
        "independent_tests",
        seed,
        ({"role": "system", "content": system}, {"role": "user", "content": user}),
        4096,
    )


def parse_audit(answer: str) -> dict[str, Any]:
    obj = _json(answer)
    if not isinstance(obj, dict) or set(obj) != {"tests"}:
        raise ValueError("shape")
    return {"tests": validate_tests(obj["tests"], lower=12, upper=24)}


def _problems(db: sqlite3.Connection, start: int, count: int):
    return db.execute(
        "select serial,family,payload,seed from accepted "
        "where version='program2_problem' and serial>=? and serial<? order by serial",
        (start, start + count),
    ).fetchall()


def solution_tasks(db: sqlite3.Connection, start: int, count: int, seed: int) -> list[Task]:
    out = []
    for serial, family, payload, row_seed in _problems(db, start, count):
        data = parse_problem(payload)
        for variant in (0, 1):
            out.append(
                solution_task(
                    int(serial), str(family), int(row_seed if row_seed is not None else seed),
                    data["question"], data["signature"], variant,
                )
            )
    return out


def audits(db: sqlite3.Connection, start: int, count: int, seed: int) -> list[Task]:
    out = []
    for serial, family, payload, row_seed in _problems(db, start, count):
        data = parse_problem(payload)
        for variant in (0, 1):
            out.append(
                audit_task(
                    int(serial), str(family), int(row_seed if row_seed is not None else seed),
                    data["question"], data["signature"], variant,
                )
            )
    return out


def _merge(tests_a: list[dict[str, Any]], tests_b: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out, seen = [], set()
    for row in tests_a + tests_b:
        marker = json.dumps(row["args"], ensure_ascii=False, sort_keys=True)
        if marker not in seen:
            seen.add(marker)
            out.append(row)
    return out


def verify_ledger(
    db_path: Path,
    out_path: Path,
    *,
    start: int,
    count: int,
    seed: int,
    browser: Any,
) -> dict[str, Any]:
    from . import wasm_judge

    con = sqlite3.connect(db_path, timeout=90)
    try:
        problems = _problems(con, start, count)
        prepared = []
        for serial, family, payload, row_seed in problems:
            data = parse_problem(payload)
            row_seed = int(row_seed if row_seed is not None else seed)
            solutions = []
            audits = []
            missing = []
            for variant in (0, 1):
                task = solution_task(int(serial), str(family), row_seed, data["question"], data["signature"], variant)
                hit = con.execute("select payload from accepted where uid=?", (task.uid,)).fetchone()
                if hit:
                    solutions.append(parse_solution(hit[0])["solution"])
                else:
                    missing.append(f"solution{variant}")
                test_task = audit_task(int(serial), str(family), row_seed, data["question"], data["signature"], variant)
                hit = con.execute("select payload from accepted where uid=?", (test_task.uid,)).fetchone()
                if hit:
                    audits.append(parse_audit(hit[0])["tests"])
                else:
                    missing.append(f"audit{variant}")
            problem_uid = form_task(int(serial), row_seed).uid
            prepared.append((int(serial), str(family), problem_uid, row_seed, data,
                             solutions, audits, missing))
    finally:
        con.close()

    verified, failures = [], []
    covered_cases = homogeneous_cases = confirmation_cases = confirmed_cases = 0
    candidate_executions = 0
    for serial, family, problem_uid, row_seed, data, solutions, audits, missing in prepared:
        if missing or len(solutions) != 2 or len(audits) != 2:
            failures.append({"serial": serial, "reason": "missing", "parts": missing})
            continue
        if solutions[0].strip() == solutions[1].strip():
            failures.append({"serial": serial, "reason": "duplicate_solution"})
            continue
        set_detail = []
        pair_ok = True
        matches = []
        covered_cases += sum(len(tests) for tests in audits)
        merged = _merge(audits[0], audits[1])
        inputs = [row["args"] for row in merged]
        positions = {json.dumps(row["args"], ensure_ascii=False, sort_keys=True): i
                     for i, row in enumerate(merged)}
        outputs = []
        for variant, solution in enumerate(solutions):
            candidate_executions += 1
            result = wasm_judge.execute(browser, solution, inputs, ms=4000)
            if result.get("error") or not isinstance(result.get("data"), list) or len(result["data"]) != len(merged):
                pair_ok = False
                outputs.append(None)
                set_detail.append({"variant": variant, "error": str(result.get("error", "shape"))[:120]})
            else:
                outputs.append(result["data"])
        for set_index, tests in enumerate(audits):
            if outputs[0] is None or outputs[1] is None:
                matches.append(0)
                continue
            ids = [positions[json.dumps(row["args"], ensure_ascii=False, sort_keys=True)] for row in tests]
            left = [outputs[0][i] for i in ids]
            right = [outputs[1][i] for i in ids]
            equal = sum(
                1 for a, b in zip(left, right, strict=True)
                if "value" in a and "value" in b and same(a["value"], b["value"])
            )
            homogeneous_cases += equal
            if equal != len(tests):
                pair_ok = False
            confirmed = sum(
                1 for row, actual in zip(tests, left, strict=True)
                if "value" in actual and same(row["expected"], actual["value"])
            )
            confirmation_cases += len(tests)
            confirmed_cases += confirmed
            matches.append(confirmed)
            set_detail.append({"set": set_index, "cases": len(tests), "implementations_equal": equal,
                               "test_matches_consensus": confirmed})
        if not pair_ok:
            failures.append({"serial": serial, "reason": "implementation_disagreement", "sets": set_detail})
            continue
        if any(good * 6 < len(tests) * 5 for good, tests in zip(matches, audits, strict=True)):
            failures.append({"serial": serial, "reason": "weak_set_confirmation", "sets": set_detail})
            continue
        if sum(matches) * 8 < sum(len(tests) for tests in audits) * 7:
            failures.append({"serial": serial, "reason": "weak_total_confirmation", "sets": set_detail})
            continue
        winner = min(solutions, key=lambda source: (len(source), source))
        verified.append({
            "serial": serial,
            "family": family,
            "seed": row_seed,
            "problem_uid": problem_uid,
            "question": data["question"],
            "signature": data["signature"],
            "solution": winner,
            "independent_solutions": 2,
            "independent_case_sets": 2,
            "covered_cases": sum(len(tests) for tests in audits),
            "test_confirmation": list(matches),
        })

    report = {
        "protocol": "two distinct independent solutions must agree on every input from two question-only test sets; each set must confirm at least 5/6 and combined confirmation at least 7/8; offline WASM execution; no target challenge set",
        "range": [start, start + count],
        "seed": seed,
        "problems_accepted": len(prepared),
        "verified": len(verified),
        "rejected": len(failures),
        "covered_cases": covered_cases,
        "homogeneous_cases": homogeneous_cases,
        "confirmation_cases": confirmation_cases,
        "confirmed_cases": confirmed_cases,
        "candidate_executions": candidate_executions,
        "failures": failures,
        "rows_sha256": hashlib.sha256(
            json.dumps(verified, ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest(),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        raise FileExistsError(out_path)
    out_path.write_text(json.dumps({"report": report, "rows": verified}, ensure_ascii=False, indent=2), encoding="utf8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("verify")
    check.add_argument("--db", type=Path, default=DEFAULT_DB)
    check.add_argument("--out", type=Path, required=True)
    check.add_argument("--start", type=int, required=True)
    check.add_argument("--count", type=int, required=True)
    check.add_argument("--seed", type=int, default=27138)
    args = parser.parse_args(argv)
    if args.command == "verify":
        if args.count <= 0 or args.count > 500 or args.start < 0:
            parser.error("invalid range")
        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            browser = p.chromium.launch()
            try:
                report = verify_ledger(args.db, args.out, start=args.start, count=args.count,
                                       seed=args.seed, browser=browser)
            finally:
                browser.close()
        print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
