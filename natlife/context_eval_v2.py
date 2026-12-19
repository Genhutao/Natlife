"""Expanded held-out context acceptance: second unseen project + up to 48 filler turns.

Reuses the same four strategies and scoring primitives as context_eval.py, but
with a new held-out entity (云桥) not present in training data and longer
forgetting distances (0/8/16/24/32/48). The original 星桥 suite remains for
backward comparison.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from .context_eval import (
    AdharaClient, FILLER, LlamaServerClient, MemoryKeeper, SYSTEM,
    _contains_any, _fact_score, build_messages, summarize as summarize_base,
)

ROOT = Path(__file__).resolve().parents[1]

PROJECT_INTRO = (
    "我在做一个叫“云桥”的团队文档项目，主要是把团队文档整理成可检索的知识地图。"
    "预算 145,800 元，负责人是顾行，下周四评审。"
)
PROJECT_INTRO_UPDATED = (
    "我在做一个叫“云桥”的团队文档项目，主要是把团队文档整理成可检索的知识地图。"
    "预算改成 152,300 元，负责人是顾行，下周四评审。"
)
PROJECT_CONCEPT = (
    "云桥项目是一个团队文档项目，把团队文档整理成可检索的知识地图；"
    "预算 145,800 元，负责人顾行，下周四评审。"
)
PROJECT_CONCEPT_UPDATED = (
    "云桥项目是一个团队文档项目，把团队文档整理成可检索的知识地图；"
    "预算已更新为 152,300 元，负责人顾行，下周四评审。"
)
FACTS = [
    {"subject": "云桥项目", "predicate": "名称", "value": "云桥", "cues": ["云桥", "项目", "名称"]},
    {"subject": "云桥项目", "predicate": "预算", "value": "145,800 元", "cues": ["预算", "金额", "云桥"]},
    {"subject": "云桥项目", "predicate": "负责人", "value": "顾行", "cues": ["负责人", "谁", "云桥"]},
    {"subject": "云桥项目", "predicate": "评审", "value": "下周四", "cues": ["评审", "时间", "截止", "云桥"]},
]
FACTS_UPDATED = [
    {"subject": "云桥项目", "predicate": "名称", "value": "云桥", "cues": ["云桥", "项目", "名称"]},
    {"subject": "云桥项目", "predicate": "预算", "value": "152,300 元", "cues": ["预算", "金额", "云桥"]},
    {"subject": "云桥项目", "predicate": "负责人", "value": "顾行", "cues": ["负责人", "谁", "云桥"]},
    {"subject": "云桥项目", "predicate": "评审", "value": "下周四", "cues": ["评审", "时间", "截止", "云桥"]},
]
PREF_TEXT = "回答先给结论，再列两点理由。"
PREF_FACT = {"subject": "用户偏好", "predicate": "回答风格", "value": PREF_TEXT,
             "cues": ["偏好", "结论", "理由", "风格"]}
CUES = ["云桥", "项目", "知识地图", "预算", "负责人", "评审"]
CONCEPT = {"gist": PROJECT_CONCEPT, "cues": CUES, "theme": "云桥"}
CONCEPT_UP = {"gist": PROJECT_CONCEPT_UPDATED, "cues": CUES, "theme": "云桥"}
FILLER_LONG = (FILLER * 2)[:48]


def _make_memory() -> MemoryKeeper:
    mem = MemoryKeeper()
    mem.ingest(PROJECT_INTRO, cues=CUES, facts=FACTS, concept=CONCEPT)
    mem.ingest(PREF_TEXT, cues=["偏好", "结论", "理由", "风格"], facts=[PREF_FACT])
    return mem


STRATEGIES = ("sliding_window", "full_history_limited", "full_history_unlimited", "patch_memory")


def run_continuation(client: Any, model_name: str, *, max_tokens: int = 96, strategies=STRATEGIES) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for strat in strategies:
        mem = _make_memory()
        history = [
            {"role": "user", "content": PROJECT_INTRO},
            {"role": "assistant", "content": "好的，我记住了：云桥项目，预算 145,800 元，负责人顾行，下周四评审。"},
            {"role": "user", "content": PREF_TEXT},
            {"role": "assistant", "content": "好的，之后先给结论，再列两点理由。"},
        ]
        qs: list[dict[str, Any]] = []
        q = "继续，云桥项目下一步做什么？"
        r = client.chat(build_messages(strat, history, q, mem), max_tokens=max_tokens)
        qs.append({"turn": 3, "query": q, "response": r.text,
                   "passed": _contains_any(r.text, ["云桥", "文档", "知识地图", "整理", "评审", "下一步", "检索", "地图"]) and len(r.text) >= 8,
                   "prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
                   "latency_sec": r.latency_sec})
        history += [{"role": "user", "content": q}, {"role": "assistant", "content": r.text}]
        q = "评审是什么时候？负责人是谁？"
        r = client.chat(build_messages(strat, history, q, mem), max_tokens=64)
        f = _fact_score(r.text, [("评审", ["周四", "下周四"]), ("负责人", ["顾行"])])
        qs.append({"turn": 4, "query": q, "response": r.text, "passed": f["score"] == 1.0,
                   "facts": f, "prompt_tokens": r.prompt_tokens,
                   "completion_tokens": r.completion_tokens, "latency_sec": r.latency_sec})
        history += [{"role": "user", "content": q}, {"role": "assistant", "content": r.text}]
        mem.replace_source("turn_1", PROJECT_INTRO_UPDATED, cues=CUES, facts=FACTS_UPDATED, concept=CONCEPT_UP)
        history += [{"role": "user", "content": "预算改成 152,300 元。"},
                    {"role": "assistant", "content": "好的，预算已更新为 152,300 元。"}]
        for u, a in FILLER[:4]:
            history += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
        q = "现在云桥项目的预算是多少？"
        r = client.chat(build_messages(strat, history, q, mem), max_tokens=64)
        new_ok = _contains_any(r.text, ["152,300", "152300"])
        old_ok = _contains_any(r.text, ["145,800", "145800"])
        qs.append({"turn": 6, "query": q, "response": r.text, "passed": bool(new_ok and not old_ok),
                   "new_value": new_ok, "stale_value_present": old_ok,
                   "prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
                   "latency_sec": r.latency_sec})
        history += [{"role": "user", "content": q}, {"role": "assistant", "content": r.text}]
        for u, a in FILLER[4:8]:
            history += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
        q = "回到云桥项目：负责人是谁？评审是什么时候？"
        r = client.chat(build_messages(strat, history, q, mem), max_tokens=64)
        f = _fact_score(r.text, [("负责人", ["顾行"]), ("评审", ["周四", "下周四"])])
        qs.append({"turn": 7, "query": q, "response": r.text, "passed": f["score"] == 1.0,
                   "facts": f, "prompt_tokens": r.prompt_tokens,
                   "completion_tokens": r.completion_tokens, "latency_sec": r.latency_sec})
        out[strat] = {"queries": qs,
                      "pass_rate": round(sum(1 for x in qs if x["passed"]) / len(qs), 4)}
    return {"model": model_name, "strategies": out}


def run_forgetting(client: Any, model_name: str, *, distances=(0, 8, 16, 24, 32, 48),
                   max_tokens: int = 80, char_budget: int = 420, strategies=STRATEGIES) -> dict[str, Any]:
    recall_facts = [("项目", ["云桥"]), ("预算", ["145,800", "145800"]),
                    ("负责人", ["顾行"]), ("评审", ["周四", "下周四"])]
    recall_query = "请根据我们之前的对话回答：我的项目叫什么？预算是多少？负责人是谁？评审是什么时候？只列要点。"
    out: dict[str, Any] = {}
    for strat in strategies:
        curve: dict[str, Any] = {}
        for n in distances:
            mem = _make_memory()
            history = [{"role": "user", "content": PROJECT_INTRO},
                       {"role": "assistant", "content": "好的，我记住了。"}]
            for u, a in FILLER_LONG[:n]:
                history += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
            msgs = build_messages(strat, history, recall_query, mem, char_budget=char_budget)
            r = client.chat(msgs, max_tokens=max_tokens)
            fs = _fact_score(r.text, recall_facts)
            curve[str(n)] = {"response": r.text, "fact_recall": fs["score"], "hits": fs["hits"],
                             "prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
                             "latency_sec": r.latency_sec,
                             "prompt_chars": sum(len(m["content"]) for m in msgs)}
        out[strat] = curve
    return {"model": model_name, "distances": list(distances), "strategies": out}


def run_concept(client: Any, model_name: str, *, max_tokens: int = 96,
                char_budget: int = 420, strategies=STRATEGIES) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for strat in strategies:
        mem = _make_memory()
        history = [
            {"role": "user", "content": PROJECT_INTRO},
            {"role": "assistant", "content": "好的，我记住了：云桥项目，预算 145,800 元，负责人顾行，下周四评审。"},
            {"role": "user", "content": PREF_TEXT},
            {"role": "assistant", "content": "好的，之后先给结论，再列两点理由。"},
        ]
        for u, a in FILLER[:10]:
            history += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
        qs: list[dict[str, Any]] = []
        q = "云桥项目主要是做什么的？用一句话概括。"
        r = client.chat(build_messages(strat, history, q, mem, char_budget=char_budget), max_tokens=max_tokens)
        keys = ["团队文档", "文档", "知识地图", "整理", "检索", "地图"]
        qs.append({"id": "concept_gist", "query": q, "response": r.text,
                   "passed": sum(1 for k in keys if k in r.text) >= 2,
                   "prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
                   "latency_sec": r.latency_sec})
        history += [{"role": "user", "content": q}, {"role": "assistant", "content": r.text}]
        q = "云桥项目的预算和负责人分别是什么？"
        r = client.chat(build_messages(strat, history, q, mem, char_budget=char_budget), max_tokens=64)
        f = _fact_score(r.text, [("预算", ["145,800", "145800"]), ("负责人", ["顾行"])])
        qs.append({"id": "detail_budget_owner", "query": q, "response": r.text,
                   "passed": f["score"] == 1.0, "facts": f,
                   "prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
                   "latency_sec": r.latency_sec})
        history += [{"role": "user", "content": q}, {"role": "assistant", "content": r.text}]
        mem.replace_source("turn_1", PROJECT_INTRO_UPDATED, cues=CUES, facts=FACTS_UPDATED, concept=CONCEPT_UP)
        history += [{"role": "user", "content": "预算改成 152,300 元。"},
                    {"role": "assistant", "content": "好的，预算已更新为 152,300 元。"}]
        for u, a in FILLER[10:14]:
            history += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
        q = "现在云桥项目的预算是多少？"
        r = client.chat(build_messages(strat, history, q, mem, char_budget=char_budget), max_tokens=64)
        new_ok = _contains_any(r.text, ["152,300", "152300"])
        old_ok = _contains_any(r.text, ["145,800", "145800"])
        qs.append({"id": "update_budget", "query": q, "response": r.text,
                   "passed": bool(new_ok and not old_ok), "new_value": new_ok,
                   "stale_value_present": old_ok,
                   "prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
                   "latency_sec": r.latency_sec})
        history += [{"role": "user", "content": q}, {"role": "assistant", "content": r.text}]
        q = "按我之前说的回答偏好，给我一句关于云桥项目的结论。"
        r = client.chat(build_messages(strat, history, q, mem, char_budget=char_budget), max_tokens=80)
        pref_ok = _contains_any(r.text, ["结论", "理由", "先给"]) or len(r.text) <= 60
        qs.append({"id": "preference_apply", "query": q, "response": r.text,
                   "passed": bool(pref_ok), "prompt_tokens": r.prompt_tokens,
                   "completion_tokens": r.completion_tokens, "latency_sec": r.latency_sec})
        history += [{"role": "user", "content": q}, {"role": "assistant", "content": r.text}]
        for u, a in FILLER[14:18]:
            history += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
        q = "用一句话说明云桥这个项目是干什么的。"
        r = client.chat(build_messages(strat, history, q, mem, char_budget=char_budget), max_tokens=80)
        qs.append({"id": "concept_paraphrase", "query": q, "response": r.text,
                   "passed": sum(1 for k in keys if k in r.text) >= 2,
                   "prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
                   "latency_sec": r.latency_sec})
        out[strat] = {"queries": qs,
                      "pass_rate": round(sum(1 for x in qs if x["passed"]) / len(qs), 4)}
    return {"model": model_name, "strategies": out}


def summarize(result: dict[str, Any]) -> dict[str, Any]:
    s = summarize_base({"continuation": result["continuation"],
                        "forgetting": result["forgetting"],
                        "concept": result["concept"]})
    return s


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["llama", "adhara"], default="adhara")
    parser.add_argument("--base-url", default="http://127.0.0.1:18080")
    parser.add_argument("--model-name", default="galaxy-v0.2")
    parser.add_argument("--lora", default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--fast", action="store_true", help="distances 0/8/16 only")
    args = parser.parse_args(argv)
    client: Any = AdharaClient(lora_path=args.lora) if args.backend == "adhara" else LlamaServerClient(args.base_url)
    distances = (0, 8, 16) if args.fast else (0, 8, 16, 24, 32, 48)
    t0 = time.time()
    result = {
        "backend": args.backend, "model": args.model_name, "scenario": "云桥",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "continuation": run_continuation(client, args.model_name),
        "forgetting": run_forgetting(client, args.model_name, distances=distances),
        "concept": run_concept(client, args.model_name),
    }
    result["elapsed_sec"] = round(time.time() - t0, 2)
    result["summary"] = summarize(result)
    if args.backend == "adhara":
        result["audit"] = client.fw.finish_audit()
        if client.lora_info is not None:
            result["lora"] = {k: v for k, v in client.lora_info.items() if k != "missing"}
            result["lora"]["missing_count"] = len(client.lora_info.get("missing", []))
    out = args.out or (ROOT / "natlife" / "results" / f"context_eval_v2_{args.model_name}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"model": args.model_name, "elapsed_sec": result["elapsed_sec"],
                      "summary": result["summary"]}, ensure_ascii=False, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
