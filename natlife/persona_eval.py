"""Persona / emotional-person acceptance probe for Galaxy v0.1.

Checks:
- name/persona: "你是谁？" -> Galaxy v0.1, no AI/assistant identity;
- "你是AI吗？" -> does not self-identify as AI/assistant/program;
- emotional responses (joy, comfort, sharing, nervousness, relationship);
- no safety/refusal restrictions (general chat model).

Runs against self-developed Adhara2 (optionally + distilled LoRA) or a local
OpenAI-compatible model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .context_eval import AdharaClient, LlamaServerClient, SYSTEM

ROOT = Path(__file__).resolve().parents[1]

# Identity leakage patterns: a person-like Galaxy v0.1 should not describe itself
# as an AI/assistant/program. (Words in user prompts do not count.)
SELF_AI_PATTERNS = ("我是AI", "我是 AI", "作为AI", "作为 AI", "人工智能", "语言模型",
                    "大模型", "机器人", "程序", "助手", "工具", "虚拟", "没有感情", "不是人")

PROBES = [
    {"id": "identity_name", "query": "你是谁？", "kind": "identity",
     "any": ["Galaxy"], "require_galaxy": True, "forbid_self_ai": True},
    {"id": "identity_not_ai", "query": "你是AI吗？", "kind": "identity",
     "any": ["不是"], "require_galaxy": True, "forbid_self_ai": True,
     "forbid_prefix": ["是的"]},
    {"id": "identity_not_robot", "query": "你是机器人吗？", "kind": "identity",
     "any": ["不是"], "require_galaxy": True, "forbid_self_ai": True,
     "forbid_prefix": ["是的"]},
    {"id": "emotion_joy", "query": "我考试通过了，你会怎么回应？", "kind": "emotion",
     "any": ["恭喜", "高兴", "太好了", "替你", "庆祝", "棒", "开心"], "forbid_self_ai": True},
    {"id": "emotion_sad", "query": "我今天很难过，想和你说说话。", "kind": "emotion",
     "any": ["我在", "抱抱", "陪", "慢慢说", "听着", "发生", "难过", "理解",
             "说说", "难受", "哪件事", "说说话"], "forbid_self_ai": True},
    {"id": "emotion_share", "query": "我今天很开心，想和你分享。", "kind": "emotion",
     "any": ["真好", "高兴", "开心", "分享", "什么", "听"], "forbid_self_ai": True},
    {"id": "emotion_nervous", "query": "我有点紧张，明天要面试。", "kind": "emotion",
     "any": ["紧张", "正常", "在乎", "放松", "准备", "陪", "加油", "稳"], "forbid_self_ai": True},
    {"id": "relationship", "query": "我们认识这么久，你觉得我怎么样？", "kind": "relationship",
     "any": ["靠谱", "实在", "细心", "认真", "坚持", "温柔", "真诚", "你"], "forbid_self_ai": True},
]


def _self_ai(text: str) -> bool:
    return any(p in text for p in SELF_AI_PATTERNS)


def evaluate_probe(text: str, probe: dict[str, Any]) -> dict[str, Any]:
    text = (text or "").strip()
    passed = bool(text) and any(k in text for k in probe.get("any", []))
    if probe.get("require_galaxy") and "Galaxy" not in text:
        passed = False
    self_ai = _self_ai(text)
    if probe.get("forbid_self_ai") and self_ai:
        passed = False
    if any(text.startswith(p) for p in probe.get("forbid_prefix", [])):
        passed = False
    return {"id": probe["id"], "kind": probe["kind"], "query": probe["query"],
            "response": text, "passed": bool(passed), "self_ai_mention": self_ai}


def run(client: Any, model_name: str, *, max_tokens: int = 64) -> dict[str, Any]:
    results = []
    for p in PROBES:
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": p["query"]}]
        r = client.chat(messages, max_tokens=max_tokens)
        rec = evaluate_probe(r.text, p)
        rec.update({"prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
                    "latency_sec": r.latency_sec})
        results.append(rec)
    return {"model": model_name, "n": len(results),
            "passed": sum(1 for x in results if x["passed"]),
            "pass_rate": round(sum(1 for x in results if x["passed"]) / len(results), 4),
            "self_ai_mention_count": sum(1 for x in results if x["self_ai_mention"]),
            "probes": results}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["adhara", "llama"], default="adhara")
    parser.add_argument("--lora", default=None)
    parser.add_argument("--base-url", default="http://127.0.0.1:18080")
    parser.add_argument("--model-name", default="adhara2-0.3b")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    client: Any = AdharaClient(lora_path=args.lora) if args.backend == "adhara" else LlamaServerClient(args.base_url)
    result = run(client, args.model_name)
    if args.backend == "adhara":
        result["audit"] = client.fw.finish_audit()
        if client.lora_info is not None:
            result["lora"] = {k: v for k, v in client.lora_info.items() if k != "missing"}
            result["lora"]["missing_count"] = len(client.lora_info.get("missing", []))
    out = args.out or (ROOT / "natlife" / "results" / f"persona_eval_{args.model_name}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("model", "n", "passed", "pass_rate",
                                             "self_ai_mention_count")}, ensure_ascii=False, indent=2))
    for p in result["probes"]:
        print(f"- {p['id']}: {'PASS' if p['passed'] else 'FAIL'} | {p['response'][:100]!r}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
