"""Extended local translation bootstrap; v1 module and report remain reproducible."""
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
    SEEDS,
    SYSTEM,
    TARGETS,
    back_overlap,
    clean_translation,
    preserves_subject,
    stable_part,
    valid_target,
)

EXTRA_SEEDS = (
    "请帮我开一下门", "我把钥匙放在桌上了", "外面正在下雨", "我今晚想早点睡",
    "这个周末你有空吗", "我们中午一起吃饭吧", "我买了两个苹果", "公交车快到了",
    "我的手机没电了", "今天路上有点堵", "你能告诉我现在几点吗", "我去楼下取个快递",
    "谢谢你愿意听我说", "我现在有点紧张", "别担心，我相信你",
    "你刚才那句话让我很难过", "我很高兴你还在", "我需要一点时间安静一下",
    "你可以安慰我一下吗", "我不是在生你的气", "我只是有点失望", "我有点想家了",
    "我今天心情很好", "请给我一点鼓励", "这个方案还需要再讨论", "我下午有一个会议",
    "这份报告明天要交", "我想先列一个计划", "这道题我还没有想明白",
    "你能解释一下这个概念吗", "我今天学到了一点新东西", "我准备开始复习了",
    "这项工作比预期更难", "我们需要重新安排时间", "请帮我检查一下这段文字",
    "我想把这件事记下来", "车站离这里远吗", "我们坐地铁去机场",
    "我把伞忘在餐厅了", "请带我去最近的医院", "这条路往前走对吗",
    "明天早上八点出发", "我把行李放在酒店了", "公园旁边有一家咖啡店",
    "你记得我把车停在哪里吗", "我想去海边看看", "我没听清，可以慢一点吗",
    "你刚才说的我有点没懂", "你可以换个说法吗", "我想听你详细讲讲",
    "请只回答重点", "你能举个简单的例子吗", "我们先停一下",
    "你愿意和我一起想办法吗", "我来演乘客，你来演司机",
    "假如你是一只猫，你会怎么回应我", "请扮演一位耐心的老师", "我把杯子放在书架上了", "请把灯关掉",
    "我想买一张去东京的票", "你能帮我写一句简短的留言吗", "我今天认识了一个新朋友",
)
ALL_SEEDS = tuple(dict.fromkeys((*SEEDS, *EXTRA_SEEDS)))
DEFAULT_OUT = ROOT / "natlife" / "adapters" / "studio" / "translation_bootstrap_v2.jsonl"
DEFAULT_REPORT = ROOT / "natlife" / "results" / "translation_bootstrap_v2.json"


def generate_extended(client, out=DEFAULT_OUT, report=DEFAULT_REPORT, *, temperature=0.0, min_overlap=0.30):
    out, report = Path(out), Path(report)
    if out.exists() or report.exists():
        raise FileExistsError("extended translation bootstrap already exists")
    rows, rejected = [], Counter()
    for source in ALL_SEEDS:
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
            rows.append(dict(
                messages=[{"role": "user", "content": prompt}],
                target=target,
                meta=dict(
                    family="translation", dataset_version=2, source_language="zh",
                    target_language=language, source=source, back_translation=back,
                    back_overlap=round(overlap, 4),
                    part=stable_part("translation_v2", language, source),
                    origin="local_qwen3.5_4b",
                ),
            ))
    if not rows:
        raise ValueError("no extended translation rows accepted")
    rows.sort(key=lambda r: (r["meta"]["target_language"], r["meta"]["source"]))
    payload = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode("utf-8")
    out.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(payload)
    counts = Counter((r["meta"]["target_language"], r["meta"]["part"]) for r in rows)
    public = dict(
        schema=2, status="local_bootstrap_only", seeds=len(ALL_SEEDS),
        added_seeds=len(EXTRA_SEEDS), target_languages=list(TARGETS),
        requested=len(ALL_SEEDS) * len(TARGETS), accepted=len(rows),
        rejected=dict(rejected),
        by_language_part={f"{lang}:{part}": n for (lang, part), n in sorted(counts.items())},
        min_back_overlap=min(r["meta"]["back_overlap"] for r in rows),
        sha256=sha256(payload).hexdigest(),
        sources={name: digest(ROOT / name) for name in (
            "natlife/translation_distill.py", "natlife/translation_distill_v2.py", "natlife/distill.py")},
        scope="Expanded synthetic translation bootstrap from a local Qwen3.5-4B GGUF. Script, pronoun and back-translation checks only; not an independent language score and not trained into Adhara.",
    )
    report.write_text(json.dumps(public, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return public


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url", default="http://127.0.0.1:18080")
    p.add_argument("--model", default="local-qwen")
    p.add_argument("--min-overlap", type=float, default=0.30)
    args = p.parse_args()
    if not 0 <= args.min_overlap <= 1:
        p.error("min-overlap must be in [0, 1]")
    client = TeacherClient(base_url=args.base_url, model=args.model, timeout=120)
    print(json.dumps(generate_extended(client, min_overlap=args.min_overlap), ensure_ascii=False))


if __name__ == "__main__":
    main()
