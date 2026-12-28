"""Export consensus-verified synthetic code only after isolation and overlap screens."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from .program_teacher import parse_problem, safe_program
from .joint_scenes import write_once

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "natlife" / "adapters" / "studio"
RESULTS = ROOT / "natlife" / "results"
MIN_ROWS = 20
DEV_DIVISOR = 5
PREFIX = "请用 Python 3 解决下面的算法题。只输出完整、可运行的代码，不要 Markdown 围栏或解释。\n"


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _norm(value: str) -> str:
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", value.casefold())


def _shingles(value: str, width: int = 8) -> set[str]:
    if len(value) < width:
        return {value}
    return {value[i : i + width] for i in range(len(value) - width + 1)}


def protected_tasks() -> list[str]:
    from .code_challenge import TASKS

    values = list(TASKS)
    try:
        from .unseen_challenge import TASKS as UNSEEN

        values.extend(UNSEEN)
    except ImportError:
        pass
    return values


def overlaps_target(question: str, protected: list[str] | None = None) -> bool:
    source = _norm(question)
    here = _shingles(source)
    for task in protected if protected is not None else protected_tasks():
        target = _norm(task)
        if target in source or source in target:
            return True
        other = _shingles(target)
        if other and len(here & other) / len(other) >= 0.72:
            return True
    return False


def build_rows(snapshot: Path | list[Path], *, protected: list[str] | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    snapshots = [snapshot] if isinstance(snapshot, Path) else list(snapshot)
    if not snapshots:
        raise ValueError("missing snapshot")
    rows, seen, serials, rejected, inputs = [], set(), set(), [], []
    for source_path in snapshots:
        payload = json.loads(source_path.read_text(encoding="utf8"))
        if not isinstance(payload, dict) or set(payload) != {"report", "rows"}:
            raise ValueError("snapshot shape")
        source = payload["rows"]
        if not isinstance(source, list):
            raise ValueError("snapshot rows")
        snapshot_sha = sha(source_path.read_text(encoding="utf8"))
        inputs.append({"path": source_path.name, "rows": len(source), "sha256": snapshot_sha})
        for item in source:
            try:
                data = parse_problem(json.dumps({"question": item["question"], "signature": item["signature"]},
                                                ensure_ascii=False))
                solution = item["solution"]
                safe_program(solution)
                serial = int(item["serial"])
                problem_uid = str(item["problem_uid"])
                identity = (int(item["seed"]), problem_uid)
                if identity in serials:
                    raise ValueError("duplicate_problem")
                serials.add(identity)
                marker = _norm(data["question"])
                if marker in seen:
                    raise ValueError("duplicate_question")
                seen.add(marker)
                if overlaps_target(data["question"], protected):
                    raise ValueError("protected_overlap")
                covered = int(item["covered_cases"])
                if covered < 24:
                    raise ValueError("test_coverage")
                rows.append({"messages": [{"role": "user", "content": PREFIX + data["question"]}],
                             "target": solution.strip(),
                             "meta": {"source": "program_teacher_consensus", "serial": serial,
                                      "problem_uid": problem_uid, "family": item["family"],
                                      "seed": int(item["seed"]), "signature": data["signature"],
                                      "covered_cases": covered, "snapshot": snapshot_sha}})
            except (KeyError, TypeError, ValueError) as exc:
                rejected.append({"snapshot": source_path.name,
                                 "serial": item.get("serial") if isinstance(item, dict) else None,
                                 "reason": str(exc)})
    if len(rows) < MIN_ROWS:
        raise ValueError(f"need at least {MIN_ROWS} accepted rows, found {len(rows)}; rejected {len(rejected)}")
    rows.sort(key=lambda row: sha(canonical(row["messages"][0]["content"])))
    train_count = len(rows) - max(1, len(rows) // DEV_DIVISOR)
    train, dev = rows[:train_count], rows[train_count:]
    keys = lambda part: {sha(canonical(row["messages"])) for row in part}
    if keys(train) & keys(dev):
        raise ValueError("split overlap")
    for row in train:
        row["meta"]["part"] = "train"
    for row in dev:
        row["meta"]["part"] = "dev"
    dataset = train + dev
    report = {"protocol": "consensus-filtered synthetic algorithm code; split by normalized question hash; no sealed target overlap",
              "snapshots": inputs, "snapshot_rows": sum(item["rows"] for item in inputs),
              "accepted": len(dataset), "train": len(train), "dev": len(dev),
              "rejected": len(rejected), "rejections": rejected,
              "dataset_sha256": sha("\n".join(canonical(row) for row in dataset))}
    return dataset, report

def export(snapshot: Path | list[Path], out: Path, report_path: Path) -> dict[str, Any]:
    rows, report = build_rows(snapshot)
    if out.exists() or report_path.exists():
        raise FileExistsError("training export already exists")
    out.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    write_once(out, ("\n".join(canonical(row) for row in rows) + "\n").encode())
    write_once(report_path, (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode())
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshots", type=Path, nargs="+")
    parser.add_argument("--tag", required=True)
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[a-zA-Z0-9_]{1,60}", args.tag):
        parser.error("invalid tag")
    report = export(args.snapshots, STORE / f"code_training_{args.tag}.jsonl",
                    RESULTS / f"code_training_{args.tag}.json")
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
