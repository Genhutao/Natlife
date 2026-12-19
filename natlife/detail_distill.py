"""Curated detail/return data for owner/deadline/budget confusion repair.

No teacher/network needed. Builds deterministic targets for all 20 training
projects and writes JSONL compatible with natlife.distill.train.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .context_eval import SYSTEM
from .distill import ALL_PROJECTS, project_memory

ROOT = Path(__file__).resolve().parents[1]


def build_rows() -> list[dict]:
    rows: list[dict] = []
    for p in ALL_PROJECTS:
        name, owner, deadline = p["name"], p["owner"], p["deadline"]
        budget, updated = p["budget"], p["updated"]
        sys_mem = SYSTEM + "\n\n【长期记忆摘要】\n" + project_memory(p)
        sys_up = SYSTEM + "\n\n【长期记忆摘要】\n" + project_memory(p, updated=True)
        specs = [
            ("detail_deadline_owner", "评审是什么时候？负责人是谁？",
             f"{deadline}评审，负责人是{owner}。"),
            ("detail_owner_deadline", "负责人是谁？评审是什么时候？",
             f"负责人是{owner}，{deadline}评审。"),
            ("detail_return", f"回到{name}项目：负责人是谁？评审是什么时候？",
             f"负责人是{owner}，{deadline}评审。"),
            ("detail_owner_deadline2", f"{name}项目由谁负责、什么时候评审？",
             f"负责人是{owner}，{deadline}评审。"),
            ("detail_budget_owner", "预算和负责人分别是什么？",
             f"预算 {budget}，负责人是{owner}。"),
            ("detail_owner_budget", "负责人和预算分别是什么？",
             f"负责人是{owner}，预算 {budget}。"),
            ("detail_deadline", "什么时候评审？", f"{deadline}评审。"),
        ]
        for qid, q, target in specs:
            rows.append({"messages": [{"role": "system", "content": sys_mem},
                                      {"role": "user", "content": q}],
                         "target": target,
                         "meta": {"project": name, "query_id": qid, "updated": False}})
        # Updated budget combined with owner (hard case).
        rows.append({
            "messages": [{"role": "system", "content": sys_up},
                         {"role": "user", "content": f"预算改成 {updated} 元。"},
                         {"role": "assistant", "content": f"好的，预算已更新为 {updated} 元。"},
                         {"role": "user", "content": "现在预算是多少？负责人是谁？"}],
            "target": f"现在预算是 {updated}，负责人是{owner}。",
            "meta": {"project": name, "query_id": "detail_updated_budget_owner", "updated": True},
        })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "natlife" / "data" / "distill_detail.jsonl")
    args = parser.parse_args()
    rows = build_rows()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"n": len(rows), "out": str(args.out), "projects": len(ALL_PROJECTS)},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
