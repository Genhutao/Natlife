"""Second-model translation selection with safe fallback to the v2 Qwen candidate."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from .continual import digest
from .distill import TeacherClient
from .translation_distill import (
    CJK,
    ROOT,
    SYSTEM,
    TARGETS,
    back_overlap,
    clean_translation,
    preserves_subject,
    valid_target,
)

V2 = ROOT / "natlife" / "adapters" / "studio" / "translation_bootstrap_v2.jsonl"
V3 = ROOT / "natlife" / "adapters" / "studio" / "translation_bootstrap_v3.jsonl"
REPORT = ROOT / "natlife" / "results" / "translation_bootstrap_v3.json"


def reviewed_target(client, source, language, *, temperature=0.0, min_overlap=0.30):
    label = TARGETS[language]
    prompt = f"把下面的中文翻译成{label}。只输出自然译文，不要解释或引号。\n{source}"
    target = clean_translation(client.chat(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        max_tokens=96, temperature=temperature,
    ))
    if not valid_target(language, target):
        return None
    back_prompt = f"把下面的{label}翻译成中文。只输出自然译文，不要解释或引号。\n{target}"
    back = clean_translation(client.chat(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": back_prompt}],
        max_tokens=96, temperature=temperature,
    ))
    if (not back or not CJK.search(back) or back_overlap(source, back) < min_overlap
            or not preserves_subject(source, back)):
        return None
    return target, back, round(back_overlap(source, back), 4)


def review(client, source_path=V2, out_path=V3, report_path=REPORT, *, temperature=0.0, min_overlap=0.30):
    source_path, out_path, report_path = Path(source_path), Path(out_path), Path(report_path)
    if out_path.exists() or report_path.exists():
        raise FileExistsError("reviewed translation dataset already exists")
    candidates = [json.loads(line) for line in source_path.read_text("utf-8").splitlines() if line.strip()]
    if not candidates:
        raise ValueError("empty translation candidates")
    rows, selected, fallback = [], 0, 0
    for old in candidates:
        meta = old["meta"]
        source, language = meta["source"], meta["target_language"]
        chosen = reviewed_target(client, source, language, temperature=temperature, min_overlap=min_overlap)
        row = json.loads(json.dumps(old, ensure_ascii=False))
        if chosen is not None:
            target, back, overlap = chosen
            row["target"] = target
            row["meta"].update(
                back_translation=back, back_overlap=overlap,
                translation_teacher="gemma-3-4b-it-q4_k_m", fallback_qwen=False,
            )
            selected += 1
        else:
            row["meta"].update(translation_teacher="qwen3.5-4b-q4_k_m", fallback_qwen=True)
            fallback += 1
        rows.append(row)
    rows.sort(key=lambda r: (r["meta"]["target_language"], r["meta"]["source"]))
    payload = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode("utf-8")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(payload)
    counts = Counter((r["meta"]["target_language"], r["meta"]["translation_teacher"]) for r in rows)
    public = dict(
        schema=3,
        status="dual_teacher_local_bootstrap_only",
        candidates=len(candidates), accepted=len(rows),
        gemma_selected=selected, qwen_fallback=fallback,
        by_language_teacher={f"{k[0]}:{k[1]}": v for k, v in sorted(counts.items())},
        min_back_overlap=min(r["meta"]["back_overlap"] for r in rows),
        sha256=sha256(payload).hexdigest(),
        sources={name: digest(ROOT / name) for name in (
            "natlife/translation_distill.py", "natlife/translation_review.py", "natlife/distill.py")},
        scope="Dual local Qwen/Gemma translation selection with back-translation, target-script and subject checks. Fallback keeps a validated Qwen candidate. Not an independent language-ability score and not yet trained into Adhara.",
    )
    report_path.write_text(json.dumps(public, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return public


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url", default="http://127.0.0.1:18080")
    p.add_argument("--model", default="local-gemma")
    p.add_argument("--min-overlap", type=float, default=0.30)
    p.add_argument("--source", type=Path, default=V2)
    p.add_argument("--out", type=Path, default=V3)
    p.add_argument("--report", type=Path, default=REPORT)
    args = p.parse_args()
    if not 0 <= args.min_overlap <= 1:
        p.error("min-overlap must be in [0,1]")
    client = TeacherClient(base_url=args.base_url, model=args.model, timeout=120)
    print(json.dumps(review(client, args.source, args.out, args.report, min_overlap=args.min_overlap), ensure_ascii=False))


if __name__ == "__main__":
    main()
