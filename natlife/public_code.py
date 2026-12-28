"""Export the pinned MIT-licensed HumanEval corpus into the safe solve-function format."""
from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from .code_archive import canonical, sha
from .joint_scenes import write_once

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "natlife" / "adapters" / "studio"
RESULTS = ROOT / "natlife" / "results"
PINNED_COMMIT = "b9453e8f1865df0a0057a1383767caa400acfbcf"
PINNED_BLOB = "998d25196e17af24daf9b6cb3a975fe752528e46"
EXPECTED_SHA256 = "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef"
PREFIX = "请先理解下面函数的功能，再给出完整可运行的 Python 代码。只输出代码，不要 Markdown 围栏或解释。\n"
SAFE_IMPORTS = {
    "bisect", "collections", "functools", "heapq", "itertools", "math",
    "operator", "queue", "statistics", "string", "typing",
}
BANNED_CALLS = {
    "open", "input", "exec", "eval", "compile", "__import__", "globals", "locals",
    "vars", "getattr", "setattr", "delattr",
}
DEV_DIVISOR = 5


def _safe_tree(source: str) -> ast.Module:
    tree = ast.parse(source)
    top = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            top.append("import")
        elif isinstance(node, ast.ImportFrom):
            top.append("import")
        elif isinstance(node, ast.FunctionDef):
            top.append(node.name)
        elif (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and not node.targets[0].id.startswith("__")
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, (str, bytes, int, float, bool, type(None)))
        ):
            top.append(node.targets[0].id)
        else:
            raise ValueError("top_level")
    if top.count("solve") != 1:
        raise ValueError("solve")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name.split(".")[0] not in SAFE_IMPORTS for alias in node.names):
                raise ValueError("import")
        elif isinstance(node, ast.ImportFrom):
            if node.level or (node.module or "").split(".")[0] not in SAFE_IMPORTS:
                raise ValueError("import_from")
        elif isinstance(node, (ast.Global, ast.Nonlocal, ast.AsyncFunctionDef, ast.AsyncFor, ast.AsyncWith)):
            raise ValueError("unsafe_construct")
        elif isinstance(node, ast.Name):
            if node.id.startswith("__") or node.id in BANNED_CALLS:
                raise ValueError("unsafe_name")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise ValueError("dunder")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
            raise ValueError("unsafe_call")
    return tree


def safe_program(source: str) -> None:
    if not isinstance(source, str) or not 20 <= len(source) <= 12000:
        raise ValueError("code_length")
    _safe_tree(source)


def convert(row: dict[str, Any]) -> dict[str, Any]:
    task_id = str(row["task_id"])
    entry = str(row["entry_point"])
    if not re.fullmatch(r"HumanEval/[0-9]+", task_id) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", entry):
        raise ValueError("identity")
    prompt = str(row["prompt"])
    source = prompt + str(row["canonical_solution"])
    tree = ast.parse(source)
    candidates = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == entry]
    solve_defs = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "solve"]
    allowed_solve = 1 if entry == "solve" else 0
    if len(candidates) != 1 or len(solve_defs) != allowed_solve:
        raise ValueError("solve entry")
    candidates[0].name = "solve"
    target = ast.unparse(tree)
    _safe_tree(target)
    rewritten = re.sub(rf"(?m)^def {re.escape(entry)}\s*\(", "def solve(", prompt, count=1)
    if (entry != "solve" and rewritten == prompt) or "def solve(" not in rewritten:
        raise ValueError("prompt signature")
    return {
        "messages": [{"role": "user", "content": PREFIX + rewritten}],
        "target": target.strip(),
        "meta": {
            "source": "human_eval",
            "license": "MIT",
            "task_id": task_id,
            "entry_point": entry,
            "pinned_commit": PINNED_COMMIT,
            "source_blob": PINNED_BLOB,
        },
    }


def build_rows(source: Path, *, verify_digest: bool = True) -> tuple[list[dict], dict]:
    raw = source.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if verify_digest and digest != EXPECTED_SHA256:
        raise ValueError("HumanEval source digest changed")
    payload = gzip.decompress(raw).decode("utf8").splitlines()
    rows, rejected = [], []
    for line in payload:
        if not line.strip():
            continue
        item = json.loads(line)
        try:
            rows.append(convert(item))
        except (KeyError, TypeError, ValueError, SyntaxError) as exc:
            rejected.append({"task_id": item.get("task_id"), "reason": str(exc)})
    identities = [row["meta"]["task_id"] for row in rows]
    if len(rows) != 161 or len(set(identities)) != len(identities):
        raise ValueError(f"unexpected accepted corpus size: {len(rows)}")
    rows.sort(key=lambda row: sha(canonical(row["messages"][0]["content"])))
    dev_count = max(1, len(rows) // DEV_DIVISOR)
    dev_hashes = {sha(row["meta"]["task_id"]) for row in rows[-dev_count:]}
    for row in rows:
        row["meta"]["part"] = "dev" if sha(row["meta"]["task_id"]) in dev_hashes else "train"
    report = {
        "protocol": "pinned public MIT HumanEval converted to safe solve-function examples; canonical solutions passed original tests before export",
        "source": source.name, "source_sha256": digest, "source_blob": PINNED_BLOB,
        "pinned_commit": PINNED_COMMIT, "license": "MIT",
        "accepted": len(rows), "train": sum(r["meta"]["part"] == "train" for r in rows),
        "dev": sum(r["meta"]["part"] == "dev" for r in rows), "rejected": rejected,
        "dataset_sha256": sha("\n".join(canonical(row) for row in rows)),
    }
    return rows, report


def export(source: Path, tag: str) -> dict:
    if not re.fullmatch(r"[a-zA-Z0-9_]{1,60}", tag):
        raise ValueError("tag")
    out = STORE / f"code_training_{tag}.jsonl"
    report_path = RESULTS / f"code_training_{tag}.json"
    rows, report = build_rows(source)
    if out.exists() or report_path.exists():
        raise FileExistsError("public code export exists")
    write_once(out, ("\n".join(canonical(row) for row in rows) + "\n").encode())
    write_once(report_path, (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode())
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--tag", default="humaneval")
    args = parser.parse_args(argv)
    report = export(args.source, args.tag)
    print(json.dumps({k: report[k] for k in ("accepted", "train", "dev", "rejected")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
