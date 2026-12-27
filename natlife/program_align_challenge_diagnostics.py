"""Static diagnostics for a sealed challenge, with no test-vector or judge access.

The report is deliberately limited to parse/tree features of one frozen answer
per branch. It can locate syntax, missing-entry, empty, and obvious control-flow
shortcomings while preserving the independent execution result as the source of
truth. It never imports a test oracle, executes a submission, or changes a seal.
"""

from __future__ import annotations

import argparse
import ast
import json
from collections import Counter
from pathlib import Path

from .continual import digest
from .program_align_fit import ROOT, path
from .program_binder_run import load
from .program_provenance import fingerprint

BRANCHES = ("parent", "aligned", "language")
NODES = (
    ast.Assign,
    ast.AnnAssign,
    ast.AugAssign,
    ast.For,
    ast.While,
    ast.If,
    ast.Return,
    ast.Call,
    ast.Import,
    ast.ImportFrom,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
)


def parse(code):
    if not code:
        return {"state": "empty", "statements": 0, "functions": 0}
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return {"state": "syntax", "statements": 0, "functions": 0}
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "solve"
    ]
    counts = Counter(type(node).__name__ for node in ast.walk(tree))
    result = {
        "state": "parsed" if functions else "missing",
        "statements": len(tree.body),
        "functions": len(functions),
        "max_depth": max((node.depth for node in _depths(tree)), default=0),
    }
    result.update(
        {
            key.lower(): counts[key]
            for key in (
                "For",
                "While",
                "If",
                "Return",
                "Call",
                "Import",
                "ImportFrom",
                "ListComp",
                "SetComp",
                "DictComp",
                "GeneratorExp",
            )
        }
    )
    if functions:
        function = functions[0]
        result.update(
            args=len(function.args.args),
            body=len(function.body),
            returns=sum(isinstance(node, ast.Return) for node in ast.walk(function)),
            loops=sum(
                isinstance(node, (ast.For, ast.While)) for node in ast.walk(function)
            ),
            conditionals=sum(isinstance(node, ast.If) for node in ast.walk(function)),
            calls=sum(isinstance(node, ast.Call) for node in ast.walk(function)),
            max_function_depth=max(
                (node.depth for node in _depths(function)), default=0
            ),
        )
    return result


def _depths(root):
    stack = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        node.depth = depth
        yield node
        stack.extend((child, depth + 1) for child in ast.iter_child_nodes(node))


def inspect(tag):
    seal = path(tag, "_challenge_seal.json")
    receipt = path(tag, "_challenge_receipt.json")
    data = load(seal)
    received = load(receipt)
    branches = tuple(received.get("branches", ()))
    if (
        received.get("seal") != digest(seal)
        or received.get("suite") != "challenge"
        or not branches
    ):
        raise ValueError("seal receipt drift")
    answers = data["answers"]
    if list(answers) != list(branches) or any(
        len(rows) != 20 for rows in answers.values()
    ):
        raise ValueError("challenge rows drift")
    items = []
    for index in range(20):
        row = {}
        for branch in branches:
            answer = answers[branch][index]
            if (
                set(answer) != {"question_sha256", "answer", "diag"}
                or not answer["question_sha256"]
                or answer["diag"].get("mode")
                != (
                    "program_reason_revision"
                    if branch != "aligned"
                    else "program_align"
                )
            ):
                raise ValueError("invalid row")
            code = answer["answer"]
            row[branch] = {"sha256": fingerprint(code), **parse(code)}
        items.append({"index": index, "branches": row})
    by_branch = {}
    for branch in branches:
        states = Counter(item["branches"][branch]["state"] for item in items)
        by_branch[branch] = {
            "states": dict(states),
            "parsed": sum(
                item["branches"][branch]["state"] == "parsed" for item in items
            ),
            "functions": sum(
                item["branches"][branch].get("functions", 0) for item in items
            ),
            "loops": sum(item["branches"][branch].get("loops", 0) for item in items),
            "calls": sum(item["branches"][branch].get("calls", 0) for item in items),
        }
    return {
        "protocol": "Static AST-only inspection after the submission seal. No hidden tests, oracle code, execution, retries, or branch choice.",
        "tag": tag,
        "seal": digest(seal),
        "branches": list(branches),
        "sources": {"script": digest(Path(__file__)), "seal": digest(seal)},
        "models": by_branch,
        "items": items,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = inspect(args.tag)
    output = (
        args.output
        or ROOT / "results" / f"program_align_{args.tag}_challenge_diagnostics.json"
    )
    if output.exists():
        raise FileExistsError(output)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(report["models"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
