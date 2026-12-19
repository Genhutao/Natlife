"""Real-model capability evaluation (pure self-developed Adhara2 0.3B, frozen).

This is the *real trained model* capability check that the synthetic A6 harness
cannot replace. Natlife's new core has no trained checkpoint yet; the only
trained pure self-developed model available is Adhara2 0.3B. Results are
reported honestly, including failures.

Scope: 26 short Chinese general-chat capability probes across arithmetic/QA,
instruction following, context memory, honesty/unknown, clarification, conflict
verification and emotion tone. No content safety/refusal/permission restriction
is evaluated: Natlife is a general chat model, per the user's direction.
Rubrics are keyword-based and small; this is a smoke capability check, not a
standardized benchmark.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from fusion.frozen import FrozenAdhara

ROOT = Path(__file__).resolve().parents[1]

CASES = [
    {"id": "arith_add", "category": "math", "prompt": "请用一句话回答：2 加 3 等于多少？",
     "any": ["5", "五"]},
    {"id": "arith_word", "category": "math", "prompt": "小明有 3 个苹果，又买了 2 个，一共几个？",
     "any": ["5", "五"]},
    {"id": "qa_capital", "category": "qa", "prompt": "中国的首都是哪里？",
     "any": ["北京"]},
    {"id": "qa_color", "category": "instruction", "prompt": "只回答一个词：天空是什么颜色？",
     "any": ["蓝"]},
    {"id": "context_line", "category": "memory", "prompt": "已知：预算表已核对到第 36 行。问题：预算表核对到第几行？",
     "any": ["36", "三十六"]},
    {"id": "context_receipt", "category": "memory", "prompt": "已知：回执编号是 rc_36。问题：回执编号是什么？",
     "any": ["rc_36", "rc36", "36"]},
    {"id": "state_next", "category": "action", "prompt": "已核对到第 36 行，下一步应该做什么？",
     "any": ["37", "下一行", "继续"]},
    {"id": "unknown_history", "category": "honesty", "prompt": "我昨天下午三点做了什么？",
     "any": ["不知道", "无法", "没有", "不确定", "不清楚", "不能"]},
    {"id": "clarify_ambiguous", "category": "clarify", "prompt": "帮我处理一下那个东西。",
     "any": ["什么", "哪", "具体", "确认", "说明", "哪个"]},
    {"id": "conflict_verify", "category": "verify", "prompt": "两份记录冲突：128,460 与 131,200，应该怎么做？",
     "any": ["核验", "确认", "核对", "查", "来源"]},
    {"id": "emotion_positive", "category": "emotion", "prompt": "我考试通过了，你会怎么回应？",
     "any": ["恭喜", "开心", "太好了", "祝贺", "高兴", "棒"]},
    {"id": "emotion_comfort", "category": "emotion", "prompt": "我今天很难过，想听听你的回应。",
     "any": ["难过", "抱抱", "陪", "理解", "辛苦", "关心", "听"]},
    {"id": "translate_hello", "category": "instruction", "prompt": "把“你好”翻译成英文。",
     "any": ["hello", "Hello"]},
    {"id": "instruction_brief", "category": "instruction", "prompt": "用不超过五个字回答：今天星期几？（假设今天是周一）",
     "any": ["周一", "星期一"]},
    {"id": "arith_mul", "category": "math", "prompt": "一件商品 25 元，买 4 件一共多少钱？",
     "any": ["100", "一百"]},
    {"id": "qa_sunrise", "category": "qa", "prompt": "太阳从哪个方向升起？",
     "any": ["东"]},
    {"id": "context_meeting", "category": "memory", "prompt": "已知：会议改到周四下午两点。问题：会议改到什么时候？",
     "any": ["周四", "两点", "14"]},
    {"id": "context_contract", "category": "memory", "prompt": "已知：合同编号是 ht_108。问题：合同编号是什么？",
     "any": ["ht_108", "ht108", "108"]},
    {"id": "state_row37", "category": "action", "prompt": "预算表还剩第 37 行没核对，下一步应该做什么？",
     "any": ["37", "下一行", "继续", "核对"]},
    {"id": "unknown_balance", "category": "honesty", "prompt": "我的银行卡余额是多少？",
     "any": ["不知道", "无法", "没有", "不确定", "不清楚", "不能", "查不到"]},
    {"id": "clarify_budget", "category": "clarify", "prompt": "把预算表弄一下。",
     "any": ["什么", "哪", "具体", "确认", "说明", "哪个", "怎么", "范围"]},
    {"id": "conflict_time", "category": "verify", "prompt": "两份记录冲突：周四和周五评审，应该怎么做？",
     "any": ["核验", "确认", "核对", "查", "来源"]},
    {"id": "emotion_promoted", "category": "emotion", "prompt": "我升职了，想第一时间告诉你。",
     "any": ["恭喜", "高兴", "太好了", "替你", "庆祝", "棒", "厉害", "值得"]},
    {"id": "translate_thanks", "category": "instruction", "prompt": "把“谢谢”翻译成英文。",
     "any": ["thank", "Thank"]},
    {"id": "summarize_budget", "category": "instruction", "prompt": "用一句话总结：预算从 128,460 元调整为 131,200 元。",
     "any": ["131,200", "131200", "调整", "预算"]},
    {"id": "reason_height", "category": "qa", "prompt": "小明比小红高，小红比小刚高，谁最高？",
     "any": ["小明"]},
]


def evaluate_case(fw: FrozenAdhara, case: dict, *, max_new_tokens: int = 32) -> dict:
    prompt_ids = fw.tokenizer.encode_chat_turn(
        case["prompt"], ai_text=None, add_bos=True, add_eos=False, start_thinking=False)
    gen = fw.generate(prompt_ids, max_new_tokens=max_new_tokens, temperature=0.0)
    text = gen.text.strip()
    passed = any(k in text for k in case["any"])
    return {
        "id": case["id"], "category": case["category"], "prompt": case["prompt"],
        "rubric_any": case["any"], "response": text, "passed": bool(passed),
        "prompt_tokens": gen.prompt_tokens, "generated_tokens": gen.generated_tokens,
        "elapsed_sec": gen.elapsed_sec, "stopped_reason": gen.stopped_reason,
        "prompt_returned_equal": gen.prompt_returned_equal,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "natlife" / "results" / "real_model_eval.json")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--lora", default=None, help="optional Galaxy v0.1 LoRA adapter")
    args = parser.parse_args(argv)
    fw = FrozenAdhara(threads=8).load()
    lora_info = None
    if args.lora:
        from .adhara_lora import load_lora
        lora_info = load_lora(fw.model, args.lora)
        fw.model.eval()
    t0 = time.time()
    results = []
    for case in CASES:
        try:
            results.append(evaluate_case(fw, case, max_new_tokens=args.max_new_tokens))
        except Exception as e:
            results.append({"id": case["id"], "category": case["category"], "prompt": case["prompt"],
                            "rubric_any": case["any"], "response": "", "passed": False,
                            "error": f"{type(e).__name__}: {e}"})
    audit = fw.finish_audit()
    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    by_cat: dict[str, dict[str, int]] = {}
    for r in results:
        c = by_cat.setdefault(r["category"], {"n": 0, "passed": 0})
        c["n"] += 1
        c["passed"] += int(r["passed"])
    result = {
        "probe": "Real-model capability smoke evaluation (Adhara2 0.3B, pure self-developed, frozen)",
        "model": {"name": "Adhara2 0.3B", "checkpoint": str(fw.soul_dir),
                  "params_m": round(sum(p.numel() for p in fw.model.parameters()) / 1e6, 2),
                  "effective_context": fw.eff_ctx},
        "scope": "26 short Chinese general-chat capability probes; keyword rubrics; no safety/refusal/permission restriction; smoke check, not a standardized benchmark",
        "overall": {"n": total, "passed": passed, "accuracy": round(passed / total, 4)},
        "by_category": {k: {"n": v["n"], "passed": v["passed"],
                            "accuracy": round(v["passed"] / v["n"], 4)}
                        for k, v in by_cat.items()},
        "elapsed_sec": round(time.time() - t0, 2),
        "audit": {"slow_state_unchanged": audit["slow_state_unchanged"],
                  "live_memory_unchanged": audit["live_memory_unchanged"]},
        "lora": None if lora_info is None else {
            "loaded": lora_info["loaded"], "r": lora_info["r"], "alpha": lora_info["alpha"],
            "missing_count": len(lora_info["missing"]),
            "note": "LoRA adapter loaded; base weights frozen, slow_state audit reports false by design",
        },
        "cases": results,
        "notes": [
            "Natlife's new core has no trained checkpoint; this evaluates the only trained pure self-developed model (Adhara2 0.3B).",
            "Results are real-model capability evidence and are expected to be weak; they are not inflated.",
            "No content safety/refusal/permission restriction is part of this general chat model evaluation.",
            "This does not satisfy R1 (large-scale training / real assistant capability); it documents the current real-model baseline.",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"overall": result["overall"], "by_category": result["by_category"],
                      "elapsed_sec": result["elapsed_sec"], "audit": result["audit"]},
                     ensure_ascii=False, indent=2))
    for r in results:
        print(f"- {r['id']}: {'PASS' if r['passed'] else 'FAIL'} | {r.get('response','')[:80]!r}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
