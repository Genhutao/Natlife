"""Conservative post-filter for dual-teacher translation candidates."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

from .continual import digest
from .translation_distill import ROOT, valid_target

V3 = ROOT / "natlife" / "adapters" / "studio" / "translation_bootstrap_v3.jsonl"
V4 = ROOT / "natlife" / "adapters" / "studio" / "translation_bootstrap_v4.jsonl"
REPORT = ROOT / "natlife" / "results" / "translation_bootstrap_v4.json"

ENTITY_GROUPS = (
    ("水", "热水", "凉水", "温水"),
    ("咖啡", "咖啡"),
    ("茶", "茶"), ("苹果", "苹果"), ("面条", "面", "拉面"), ("钥匙", "钥匙"),
    ("杯子", "玻璃杯", "水杯"), ("行李", "行李"), ("酒店", "酒店", "宾馆"), ("图书馆", "图书馆"),
    ("医院", "医院"), ("车站", "车站"), ("地铁", "地铁"), ("窗户", "窗"),
    ("老师", "老师", "教师"), ("朋友", "朋友"), ("猫", "猫"), ("司机", "司机"),
    ("乘客", "乘客"), ("手机", "手机"), ("会议", "会议"), ("报告", "报告"),
    ("计划", "计划"), ("时间", "时间"), ("雨", "雨"), ("风", "风"),
)
INCOMPLETE = re.compile(r"(?:まだ|とても|すこし|少し|ちょっと|を|へ)$")


def stripped(text):
    return re.sub(r"[。.!！?？\s]+$", "", (text or "").strip())


def content_preserved(source, back):
    for group in ENTITY_GROUPS:
        if any(token in source for token in group):
            if not any(token in back for token in group):
                return False
    return True


def complete_target(language, text):
    if language == "ja" and INCOMPLETE.search(stripped(text)):
        return False
    return valid_target(language, text)


def filter_rows(rows):
    accepted, rejected = [], Counter()
    for row in rows:
        meta = row["meta"]
        language = meta["target_language"]
        if not str(meta.get("translation_teacher", "")).startswith("gemma"):
            rejected["fallback_teacher"] += 1
            continue
        if not complete_target(language, row["target"]):
            rejected["incomplete_or_invalid_target"] += 1
            continue
        if not content_preserved(meta["source"], meta["back_translation"]):
            rejected["entity_mismatch"] += 1
            continue
        accepted.append(row)
    return accepted, rejected


def run(source=V3, out=V4, report=REPORT):
    source, out, report = Path(source), Path(out), Path(report)
    if out.exists() or report.exists():
        raise FileExistsError("filtered translation dataset already exists")
    rows = [json.loads(line) for line in source.read_text("utf-8").splitlines() if line.strip()]
    accepted, rejected = filter_rows(rows)
    if not accepted:
        raise ValueError("no rows survived translation filter")
    accepted.sort(key=lambda r: (r["meta"]["target_language"], r["meta"]["source"]))
    payload = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in accepted).encode("utf-8")
    out.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(payload)
    counts = Counter(r["meta"]["target_language"] for r in accepted)
    public = dict(
        schema=4, status="filtered_local_bootstrap_only", candidates=len(rows),
        accepted=len(accepted), rejected=dict(rejected),
        by_language=dict(sorted(counts.items())),
        min_back_overlap=min(r["meta"]["back_overlap"] for r in accepted),
        sha256=sha256(payload).hexdigest(),
        sources={name: digest(ROOT / name) for name in (
            "natlife/translation_distill.py", "natlife/translation_review.py",
            "natlife/translation_filter.py", "natlife/distill.py")},
        scope="Conservative local translation filter: Gemma-selected rows only, entity-group preservation and complete Japanese endings. Not trained and not an ability score.",
    )
    report.write_text(json.dumps(public, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return public


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=V3)
    p.add_argument("--out", type=Path, default=V4)
    p.add_argument("--report", type=Path, default=REPORT)
    args = p.parse_args()
    print(json.dumps(run(args.source, args.out, args.report), ensure_ascii=False))
