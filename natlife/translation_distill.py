"""Conservative multilingual translation bootstrap from a local teacher.

Raw generated pairs stay in the ignored adapter directory. The public report
contains only counts, hashes and rejection categories. Back-translation and
target-script checks filter semantically drifted or malformed samples.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

from .continual import digest
from .distill import TeacherClient

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "natlife" / "adapters" / "studio" / "translation_bootstrap.jsonl"
REPORT = ROOT / "natlife" / "results" / "translation_bootstrap.json"
SYSTEM = "你是翻译器。只输出译文，不解释、不加引号、不输出思考过程。"

SEEDS = (
    "你好", "谢谢", "对不起", "早上好", "晚安", "我今天很累", "我现在有点难过",
    "我今天很开心", "你愿意陪我聊一会儿吗", "我昨天去了图书馆", "明天会下雨吗",
    "我中午吃了面条", "请慢一点说", "我没听明白，能再说一遍吗", "这本书很有意思",
    "我想学一门新语言", "工作太多了，我需要休息", "我们一起散步吧",
    "你还记得我说过的话吗", "请不要担心，我会想办法", "这个计划还需要修改",
    "谢谢你一直听我说话", "我还没有决定", "我们明天见", "你能帮我一个忙吗",
    "我不太确定，但愿意试试", "今天的风有点大", "我想喝一杯热水",
    "请把窗户打开", "你刚才说什么", "我们坐地铁去车站", "这个问题我还不会",
)
TARGETS = {"ja": "日语", "en": "英语"}
KANA = re.compile(r"[\u3040-\u30ff]")
LATIN = re.compile(r"[A-Za-z]")
CJK = re.compile(r"[\u4e00-\u9fff]")
PREFACE = re.compile(r"^(?:译文|翻译|答案)\s*[:：]\s*")


def clean_translation(text):
    if not isinstance(text, str):
        return ""
    value = text.strip()
    value = re.sub(r"^```[A-Za-z0-9_-]*\s*", "", value)
    value = re.sub(r"\s*```$", "", value).strip()
    value = PREFACE.sub("", value).strip()
    if len(value) >= 2 and value[0] in "\"“「『'" and value[-1] in "\"”」』'":
        value = value[1:-1].strip()
    return value


def valid_target(language, text):
    if not text or len(text) > 96 or "\n" in text or "\r" in text:
        return False
    if any(bad in text for bad in ("翻译成", "译文是", "作为翻译", "我无法", "不能翻译")):
        return False
    if language == "ja":
        return bool(KANA.search(text))
    if language == "en":
        return bool(LATIN.search(text)) and not CJK.search(text)
    return False


def normalized(text):
    return re.sub(r"[^0-9A-Za-z\u4e00-\u9fff\u3040-\u30ff]", "", text.lower())


def grams(text):
    value = normalized(text)
    if len(value) < 2:
        return {value} if value else set()
    return {value[i : i + 2] for i in range(len(value) - 1)}


def back_overlap(source, back):
    left, right = grams(source), grams(back)
    if not left or not right:
        return 0.0
    if len(left) <= 2:
        chars = set(normalized(source)) & set(normalized(back))
        return len(chars) / max(1, len(set(normalized(source))))
    return len(left & right) / max(1, len(left))


def preserves_subject(source, back):
    """Reject a back-translation that swaps who said or experienced the clause."""
    if "我说" in source and not any(word in back for word in ("我说", "我的话", "我讲", "我提", "我告诉")):
        return False
    if "你说" in source and not any(word in back for word in ("你说", "你的话", "你讲", "你提", "你告诉")):
        return False
    if "你" in source and "我" not in source and "你" not in back and "我" in back:
        return False
    if "我" in source and "你" not in source and "我" not in back and "你" in back:
        return False
    return True


def stable_part(*parts):
    digest_value = sha256("\x1f".join(parts).encode("utf-8")).digest()[0]
    return "dev" if digest_value % 8 == 0 else "train"


def generate(client, out=PRIVATE, report=REPORT, *, temperature=0.0, min_overlap=0.30):
    out, report = Path(out), Path(report)
    if out.exists() or report.exists():
        raise FileExistsError("translation bootstrap already exists")
    rows, rejected = [], Counter()
    for source in SEEDS:
        for language, label in TARGETS.items():
            prompt = f"把下面的中文翻译成{label}。只输出自然译文，不要解释或引号。\n{source}"
            raw = client.chat(
                [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                max_tokens=96, temperature=temperature,
            )
            target = clean_translation(raw)
            if not valid_target(language, target):
                rejected["invalid_target"] += 1
                continue
            back_prompt = f"把下面的{label}翻译成中文。只输出自然译文，不要解释或引号。\n{target}"
            back_raw = client.chat(
                [{"role": "system", "content": SYSTEM}, {"role": "user", "content": back_prompt}],
                max_tokens=96, temperature=temperature,
            )
            back = clean_translation(back_raw)
            overlap = back_overlap(source, back)
            if (not back or not CJK.search(back) or overlap < min_overlap
                    or not preserves_subject(source, back)):
                rejected["back_translation_mismatch"] += 1
                continue
            row = dict(
                messages=[{"role": "user", "content": prompt}],
                target=target,
                meta=dict(
                    family="translation", source_language="zh", target_language=language,
                    source=source, back_translation=back, back_overlap=round(overlap, 4),
                    part=stable_part("translation", language, source), origin="local_qwen3.5_4b",
                ),
            )
            rows.append(row)
    if not rows:
        raise ValueError("no translation rows accepted")
    rows.sort(key=lambda r: (r["meta"]["target_language"], r["meta"]["source"]))
    payload = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows).encode("utf-8")
    out.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(payload)
    counts = Counter((row["meta"]["target_language"], row["meta"]["part"]) for row in rows)
    public = dict(
        schema=1,
        status="local_bootstrap_only",
        seeds=len(SEEDS),
        target_languages=list(TARGETS),
        requested=len(SEEDS) * len(TARGETS),
        accepted=len(rows),
        rejected=dict(rejected),
        by_language_part={f"{lang}:{part}": count for (lang, part), count in sorted(counts.items())},
        min_back_overlap=min(row["meta"]["back_overlap"] for row in rows),
        sha256=sha256(payload).hexdigest(),
        sources={name: digest(ROOT / name) for name in ("natlife/translation_distill.py", "natlife/distill.py")},
        scope="Local Qwen3.5-4B translation bootstrap with target-script and back-translation checks. Synthetic pilot; not an independent language-ability score and not yet trained into Adhara.",
    )
    report.write_text(json.dumps(public, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return public


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18080")
    parser.add_argument("--model", default="local-qwen")
    parser.add_argument("--out", type=Path, default=PRIVATE)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--min-overlap", type=float, default=0.30)
    args = parser.parse_args()
    if not 0 <= args.min_overlap <= 1:
        parser.error("min-overlap must be in [0, 1]")
    client = TeacherClient(base_url=args.base_url, model=args.model, timeout=120)
    public = generate(client, args.out, args.report, min_overlap=args.min_overlap)
    print(json.dumps(public, ensure_ascii=False))


if __name__ == "__main__":
    main()
