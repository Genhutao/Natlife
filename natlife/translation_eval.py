"""Evaluate a translation adapter on the untouched v4 development slice."""
from __future__ import annotations

import argparse
from collections import defaultdict
from difflib import SequenceMatcher
from hashlib import sha256
import json
from pathlib import Path
import time

from .continual import digest

ROOT = Path(__file__).resolve().parents[1]
from .distill import messages_to_prompt_ids
from .translation_distill import clean_translation, normalized

STORE = ROOT / "natlife" / "adapters" / "studio"
RESULTS = ROOT / "natlife" / "results"


def score_translation(predicted, expected):
    left, right = normalized(clean_translation(predicted)), normalized(clean_translation(expected))
    ratio = SequenceMatcher(None, left, right).ratio() if left or right else 0.0
    return dict(exact=left == right and bool(left), similarity=round(ratio, 4), near=ratio >= 0.75)


def evaluate(tag="translation_v4", *, adapter=True, threads=2, limit=64, dev_path=None):
    from fusion.frozen import FrozenAdhara
    from .adhara_lora import load_lora

    dev_path = Path(dev_path) if dev_path else STORE / f"{tag}.dev.jsonl"
    rows = [json.loads(line) for line in dev_path.read_text("utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError("empty dev translation rows")
    report_tag = tag if adapter else f"base_{tag}"
    report_path = RESULTS / f"translation_eval_{report_tag}.json"
    if report_path.exists():
        raise FileExistsError(report_path)
    fw = FrozenAdhara(threads=threads).load()
    lora = None
    if adapter:
        lora = load_lora(fw.model, STORE / f"{tag}.pt")
        if lora["unexpected"]:
            raise ValueError("adapter contains unexpected tensors")
    fw.model.eval()
    cases = []
    start = time.time()
    for row in rows:
        ids = messages_to_prompt_ids(fw.tokenizer, row["messages"])
        budget = min(limit, fw.eff_ctx - len(ids))
        if budget < 16:
            cases.append(dict(language=row["meta"]["target_language"], status="prompt_length",
                              exact=False, near=False, similarity=0.0))
            continue
        gen = fw.generate(ids, max_new_tokens=budget, temperature=0.0)
        predicted = clean_translation(gen.text)
        result = score_translation(predicted, row["target"])
        cases.append(dict(language=row["meta"]["target_language"], predicted=predicted,
                          expected=row["target"], status="ok", **result,
                          prompt_tokens=gen.prompt_tokens, generated_tokens=gen.generated_tokens,
                          elapsed_sec=gen.elapsed_sec))
    groups = defaultdict(list)
    for case in cases:
        groups[case["language"]].append(case)
    public = dict(
        tag=report_tag, adapter=adapter, rows=len(rows), limit=limit, threads=threads,
        exact=sum(c["exact"] for c in cases), near=sum(c["near"] for c in cases),
        mean_similarity=round(sum(c["similarity"] for c in cases) / len(cases), 4),
        by_language={
            lang: dict(total=len(items), exact=sum(c["exact"] for c in items),
                       near=sum(c["near"] for c in items),
                       mean_similarity=round(sum(c["similarity"] for c in items) / len(items), 4))
            for lang, items in sorted(groups.items())
        },
        elapsed=round(time.time() - start, 2),
        dev_sha256=digest(dev_path),
        adapter_sha256=digest(STORE / f"{tag}.pt") if adapter else None,
        lora=lora,
        scope="Greedy translation generation on the held-out synthetic v4 dev slice. Exact/near comparison only; not general multilingual competence.",
    )
    private = STORE / f"translation_eval_{report_tag}.cases.json"
    private.write_text(json.dumps(cases, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report_path.write_text(json.dumps(public, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return public


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", default="translation_v4")
    p.add_argument("--base-only", action="store_true")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--limit", type=int, default=64)
    p.add_argument("--dev-path", type=Path)
    args = p.parse_args()
    info = evaluate(args.tag, adapter=not args.base_only, threads=args.threads,
                    limit=args.limit, dev_path=args.dev_path)
    print(json.dumps({k: info[k] for k in ("tag", "rows", "exact", "near", "mean_similarity", "elapsed")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
