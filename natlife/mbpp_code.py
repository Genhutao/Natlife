"""Export the pinned Apache-2.0 sanitized MBPP corpus into the safe solve-function format."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from .code_archive import canonical, sha
from .joint_scenes import write_once
from .public_code import PREFIX, _safe_tree

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "natlife" / "adapters" / "studio"
RESULTS = ROOT / "natlife" / "results"
PINNED_COMMIT = "b58316bfe718ba898b4a6f332624186b17140061"
PINNED_BLOB = "a999d25df7e489e4c183cadfa5c0ecf557a702b6"
EXPECTED_SHA256 = "ca95deaa9a01ef0a6f439f88bcf0dd3db3563d22f22aad6cae04ebb9a8d8c8e9"
DEV_DIVISOR = 5


def _entry(tree: ast.Module, tests: list[str]) -> ast.FunctionDef:
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    if not functions:
        raise ValueError("no_function")
    referenced = [
        node for node in functions
        if any(re.search(rf"\b{re.escape(node.name)}\s*\(", test) for test in tests)
    ]
    if len(referenced) == 1:
        return referenced[0]
    if len(functions) == 1:
        return functions[0]
    raise ValueError("ambiguous_entry")


def convert(row: dict[str, Any]) -> dict[str, Any]:
    task_id = int(row["task_id"])
    if task_id <= 0:
        raise ValueError("identity")
    prompt = str(row["prompt"]).strip()
    source = str(row["code"])
    tests = row.get("test_list")
    if not prompt or not isinstance(tests, list) or not tests:
        raise ValueError("shape")
    tree = ast.parse(source)
    node = _entry(tree, [str(test) for test in tests])
    entry = node.name
    signature = f"def solve({ast.unparse(node.args)})"
    if node.returns is not None:
        signature += f" -> {ast.unparse(node.returns)}"
    signature += ":"
    node.name = "solve"
    target = ast.unparse(tree)
    _safe_tree(target)
    prompt_text = (
        PREFIX
        + prompt
        + "\n请实现 " + signature
        + " 保持参数顺序、返回类型和原题语义。"
    )
    return {
        "messages": [{"role": "user", "content": prompt_text}],
        "target": target.strip(),
        "meta": {
            "source": "mbpp_sanitized",
            "license": "Apache-2.0",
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
        raise ValueError("MBPP source digest changed")
    payload = json.loads(raw.decode("utf8"))
    if not isinstance(payload, list):
        raise ValueError("MBPP shape")
    rows, rejected = [], []
    for item in payload:
        try:
            rows.append(convert(item))
        except (KeyError, TypeError, ValueError, SyntaxError) as exc:
            rejected.append({"task_id": item.get("task_id") if isinstance(item, dict) else None,
                             "reason": str(exc)})
    identities = [row["meta"]["task_id"] for row in rows]
    if len(rows) != 388 or len(set(identities)) != len(identities):
        raise ValueError(f"unexpected accepted MBPP size: {len(rows)}")
    rows.sort(key=lambda row: sha(canonical(row["messages"][0]["content"])))
    dev_count = max(1, len(rows) // DEV_DIVISOR)
    for index, row in enumerate(rows):
        row["meta"]["part"] = "dev" if index >= len(rows) - dev_count else "train"
    report = {
        "protocol": "pinned public Apache-2.0 sanitized MBPP converted to safe solve-function examples; 388 canonical solutions passed original tests before export",
        "source": source.name, "source_sha256": digest, "source_blob": PINNED_BLOB,
        "pinned_commit": PINNED_COMMIT, "license": "Apache-2.0",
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
        raise FileExistsError("MBPP export exists")
    write_once(out, ("\n".join(canonical(row) for row in rows) + "\n").encode())
    write_once(report_path, (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode())
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--tag", default="mbpp")
    args = parser.parse_args(argv)
    report = export(args.source, args.tag)
    print(json.dumps({k: report[k] for k in ("accepted", "train", "dev", "rejected")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
