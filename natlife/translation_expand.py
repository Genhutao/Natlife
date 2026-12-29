"""Generate additional Chinese seeds locally, translate them, and merge with v4."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

from .continual import digest
from .distill import TeacherClient
from .translation_distill import (
    CJK, ROOT, SYSTEM, TARGETS, back_overlap, clean_translation,
    preserves_subject, stable_part, valid_target,
)

STORE = ROOT / "natlife" / "adapters" / "studio"
V4 = STORE / "translation_bootstrap_v4.jsonl"
SEEDS = STORE / "translation_seeds_v5.txt"
V5_RAW = STORE / "translation_bootstrap_v5_qwen.jsonl"
V5_REPORT = ROOT / "natlife" / "results" / "translation_bootstrap_v5_qwen.json"
V6 = STORE / "translation_bootstrap_v6_merged.jsonl"
V6_REPORT = ROOT / "natlife" / "results" / "translation_bootstrap_v6_merged.json"

CATEGORIES = (
    ("日常起居", "起床、洗漱、吃饭、出门、回家、睡觉等"),
    ("情绪感受", "开心、难过、紧张、疲惫、放松、失望等"),
    ("工作学习", "会议、报告、任务、复习、课程、同事、计划等"),
    ("出行问路", "地铁、公交、车站、机场、酒店、路线、行李等"),
    ("饮食口味", "早餐、午餐、面条、水果、茶、咖啡、点餐等"),
    ("人际交往", "感谢、道歉、请求、陪伴、告别、约定等"),
    ("健康不适", "头疼、感冒、休息、医院、吃药、睡眠等"),
    ("澄清沟通", "没听清、换个说法、例子、重复、解释、确认等"),
    ("计划决定", "时间安排、改期、选择、考虑、决定、准备等"),
    ("角色想象", "扮演、故事、假如、角色对话、创意情境等"),
)
PREFIX = re.compile(r"^\s*(?:\d+[.、)]|[-*•])\s*")
BAD = re.compile(r"以下是|共.*句|翻译|主题[:：]|例句|说明[:：]")


def parse_seed_lines(text, limit=8):
    out = []
    for raw in text.splitlines():
        line = PREFIX.sub("", raw.strip()).strip(" \"“”「」『』")
        if not 4 <= len(line) <= 38 or len(CJK.findall(line)) < 3 or BAD.search(line):
            continue
        if line not in out:
            out.append(line)
        if len(out) >= limit:
            break
    return out


def generate_seeds(client, per_category=8, out=SEEDS):
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    seeds, rejected = [], 0
    for topic, hint in CATEGORIES:
        prompt = (
            f"请写{per_category}句自然、简短、互不重复的中文口语句子，主题是{topic}（{hint}）。"
            "每行一句，只输出句子，不要编号、标题、解释或引号。"
        )
        raw = client.chat(
            [{"role": "system", "content": "你是中文口语语料生成器，只输出句子。"},
             {"role": "user", "content": prompt}],
            max_tokens=320, temperature=0.0,
        )
        picked = parse_seed_lines(raw, per_category)
        rejected += per_category - len(picked)
        for line in picked:
            if line not in seeds:
                seeds.append(line)
    if len(seeds) < 30:
        raise ValueError("too few generated seeds")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(seeds) + "\n", encoding="utf-8")
    return dict(seeds=len(seeds), per_category=per_category, rejected_lines=rejected,
                sha256=digest(out), categories=[name for name, _ in CATEGORIES])


def translate_seeds(client, seeds_path=SEEDS, out=V5_RAW, report=V5_REPORT, *, temperature=0.0, min_overlap=.30):
    seeds_path, out, report = Path(seeds_path), Path(out), Path(report)
    if out.exists() or report.exists():
        raise FileExistsError("v5 translation output exists")
    seeds = [line.strip() for line in seeds_path.read_text("utf-8").splitlines() if line.strip()]
    rows, rejected = [], Counter()
    for source in seeds:
        for language, label in TARGETS.items():
            prompt = f"把下面的中文翻译成{label}。只输出自然译文，不要解释或引号。\n{source}"
            target = clean_translation(client.chat(
                [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                max_tokens=96, temperature=temperature,
            ))
            if not valid_target(language, target):
                rejected["invalid_target"] += 1
                continue
            back = clean_translation(client.chat(
                [{"role": "system", "content": SYSTEM},
                 {"role": "user", "content": f"把下面的{label}翻译成中文。只输出自然译文，不要解释或引号。\n{target}"}],
                max_tokens=96, temperature=temperature,
            ))
            overlap = back_overlap(source, back)
            if (not back or not CJK.search(back) or overlap < min_overlap
                    or not preserves_subject(source, back)):
                rejected["back_translation_mismatch"] += 1
                continue
            rows.append(dict(
                messages=[{"role": "user", "content": prompt}], target=target,
                meta=dict(source=source, target_language=language, source_language="zh",
                          family="translation", dataset_version=5, back_translation=back,
                          back_overlap=round(overlap, 4),
                          part=stable_part("translation_v5", language, source),
                          origin="local_qwen3.5_4b", translation_teacher="qwen3.5-4b-q4_k_m"),
            ))
    if not rows:
        raise ValueError("no v5 translation rows accepted")
    rows.sort(key=lambda r: (r["meta"]["target_language"], r["meta"]["source"]))
    payload = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode("utf-8")
    out.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(payload)
    public = dict(schema=5, status="local_bootstrap_candidates", seeds=len(seeds),
                  requested=len(seeds)*len(TARGETS), accepted=len(rows), rejected=dict(rejected),
                  seeds_sha256=digest(seeds_path), sha256=sha256(payload).hexdigest(),
                  sources={k: digest(ROOT/k) for k in ("natlife/translation_expand.py","natlife/translation_distill.py","natlife/distill.py")})
    report.write_text(json.dumps(public, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return public


def merge(parts=(V4, STORE/"translation_bootstrap_v5_filtered.jsonl"), out=V6, report=V6_REPORT):
    parts, out, report = [Path(p) for p in parts], Path(out), Path(report)
    if out.exists() or report.exists():
        raise FileExistsError("merged translation output exists")
    rows, seen = [], set()
    for part in parts:
        for line in part.read_text("utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line); key = (row["meta"]["source"], row["meta"]["target_language"])
            if key in seen:
                continue
            seen.add(key); row["meta"]["dataset_version"] = 6; rows.append(row)
    rows.sort(key=lambda r: (r["meta"]["target_language"], r["meta"]["source"]))
    payload = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode("utf-8")
    out.parent.mkdir(parents=True, exist_ok=True); report.parent.mkdir(parents=True, exist_ok=True); out.write_bytes(payload)
    counts = Counter((r["meta"]["target_language"], r["meta"]["part"]) for r in rows)
    public = dict(schema=6, status="merged_filtered_local_bootstrap", accepted=len(rows),
                  by_language_part={f"{k[0]}:{k[1]}": v for k, v in sorted(counts.items())},
                  sha256=sha256(payload).hexdigest(),
                  parts={str(p.relative_to(ROOT)): digest(p) for p in parts},
                  sources={k: digest(ROOT/k) for k in ("natlife/translation_expand.py","natlife/distill.py")},
                  scope="v4 plus dual-teacher-filtered v5 local translation data. Not trained or independently scored.")
    report.write_text(json.dumps(public, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return public
