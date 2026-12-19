"""Context acceptance harness: multi-turn continuation, forgetting curve, concept context.

Runs the same scripted conversations against:
- a local llama.cpp OpenAI-compatible server (RX 5500 XT Vulkan), and/or
- frozen Adhara2 0.3B (CPU, pure self-developed baseline).

Context strategies:
- sliding_window: only the last 2 turns (fast-forgetting baseline)
- full_history_limited: all history truncated to a low char budget (oldest dropped)
- full_history_unlimited: all history within model context (upper baseline, token-heavy)
- patch_memory: compact gist/claim/concept memory from our PatchMemoryBridge + last turn

Facts are stored in PatchMemory as episode/claim/concept patches; updates replace the
old source so stale values are not resurrected. No safety/refusal restrictions.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fusion.patch_memory import PatchMemory, PatchStore
from .adapters import PatchMemoryBridge

ROOT = Path(__file__).resolve().parents[1]

SYSTEM = ("你是 Galaxy v0.1，一个谨慎、务实、有情感的个人长期伙伴。用自然、有温度的方式和用户相处，"
          "自然接续对话，记住用户说过的事实和你们之间的事；回答简洁、先给结论，不知道就坦白说。")

# --- fixed filler bank (unrelated small talk; not stored in patch memory) ---
FILLER: list[tuple[str, str]] = [
    ("今天天气怎么样？", "今天多云，温度适中，适合出门走走。"),
    ("推荐一种适合下午喝的茶。", "可以试试乌龙茶，清爽不腻。"),
    ("通勤路上一般听什么？", "可以听轻音乐或播客，放松一下。"),
    ("午饭吃什么比较好？", "清淡一点的话，米饭配时蔬和鸡蛋就很好。"),
    ("晚上适合做什么运动？", "散步或拉伸都不错，别太晚做剧烈运动。"),
    ("周末想去公园，带什么？", "带水、防晒和一件薄外套就够了。"),
    ("怎么让房间更整洁？", "先收桌面，再把物品按使用频率归位。"),
    ("手机电量掉得快怎么办？", "检查后台应用和屏幕亮度，必要时换电池。"),
    ("有什么好看的纪录片？", "自然和人文类都可以，挑评分高的先看一集。"),
    ("怎么缓解眼睛疲劳？", "每用眼一段时间就远眺几分钟，保证休息。"),
    ("咖啡和茶哪个提神？", "看个人耐受，下午别喝太多以免影响睡眠。"),
    ("怎样整理电脑文件？", "按项目和年份建文件夹，定期归档临时文件。"),
    ("冬天怎么穿比较暖？", "内层保暖、中层锁温、外层防风，分层穿更灵活。"),
    ("推荐一首轻松的歌。", "可以听听原声吉他或轻爵士，节奏舒缓。"),
    ("怎么养成早睡习惯？", "固定睡前流程，睡前一小时少看屏幕。"),
    ("读书笔记怎么做？", "先记一句摘要，再写自己的问题和例子。"),
    ("周末适合做什么菜？", "番茄炒蛋或清蒸鱼都简单，搭配蔬菜。"),
    ("怎么提高专注力？", "一次只做一件事，把手机放到够不着的地方。"),
    ("房间适合放什么绿植？", "绿萝或虎皮兰都比较好养。"),
    ("怎么准备一次短途旅行？", "列清单：证件、充电器、衣物、常用药。"),
    ("早餐吃什么比较顶饱？", "燕麦、鸡蛋和水果，简单又耐饿。"),
    ("怎么让说话更有条理？", "先说结论，再给两三个理由，最后说下一步。"),
    ("雨天出门注意什么？", "带伞、穿防滑鞋，注意路面和视线。"),
    ("怎么保存重要照片？", "至少两份备份，一份本地一份云端。"),
    ("如何减少拖延？", "把任务拆成十分钟能开始的小步骤。"),
    ("养猫需要注意什么？", "饮食、疫苗和饮水都要规律，保持环境安静。"),
    ("推荐一个简单的放松方法？", "慢慢深呼吸几次，把注意力放回当下。"),
    ("怎么挑选一本书？", "先看目录和第一章，判断是否解决你的问题。"),
    ("长时间坐着怎么办？", "每小时起身活动两分钟，伸展肩颈。"),
    ("怎么安排一周计划？", "先定三个关键目标，再给每天留出缓冲时间。"),
    ("夏天如何防晒？", "避开正午暴晒，出门涂防晒并戴帽子。"),
    ("怎样和家人更好地沟通？", "先听完对方，再复述确认，最后表达自己的需要。"),
]

PROJECT_INTRO = (
    "我在做一个叫“星桥”的个人知识库项目，主要是把零散笔记整理成可检索的主题卡片。"
    "预算 128,460 元，负责人是周宁，下周五评审。"
)
PROJECT_INTRO_UPDATED = (
    "我在做一个叫“星桥”的个人知识库项目，主要是把零散笔记整理成可检索的主题卡片。"
    "预算改成 131,200 元，负责人是周宁，下周五评审。"
)
PROJECT_CONCEPT = (
    "星桥项目是一个个人知识库项目，把零散笔记整理成可检索的主题卡片；"
    "预算 128,460 元，负责人周宁，下周五评审。"
)
PROJECT_CONCEPT_UPDATED = (
    "星桥项目是一个个人知识库项目，把零散笔记整理成可检索的主题卡片；"
    "预算已更新为 131,200 元，负责人周宁，下周五评审。"
)
FACTS = [
    {"subject": "星桥项目", "predicate": "名称", "value": "星桥", "cues": ["星桥", "项目", "名称"]},
    {"subject": "星桥项目", "predicate": "预算", "value": "128,460 元", "cues": ["预算", "金额", "星桥"]},
    {"subject": "星桥项目", "predicate": "负责人", "value": "周宁", "cues": ["负责人", "谁", "星桥"]},
    {"subject": "星桥项目", "predicate": "评审", "value": "下周五", "cues": ["评审", "时间", "截止", "星桥"]},
]
FACTS_UPDATED = [
    {"subject": "星桥项目", "predicate": "名称", "value": "星桥", "cues": ["星桥", "项目", "名称"]},
    {"subject": "星桥项目", "predicate": "预算", "value": "131,200 元", "cues": ["预算", "金额", "星桥"]},
    {"subject": "星桥项目", "predicate": "负责人", "value": "周宁", "cues": ["负责人", "谁", "星桥"]},
    {"subject": "星桥项目", "predicate": "评审", "value": "下周五", "cues": ["评审", "时间", "截止", "星桥"]},
]
PREFERENCE_TEXT = "回答尽量简洁，先给结论。"
PREFERENCE_FACT = {"subject": "用户偏好", "predicate": "回答风格", "value": PREFERENCE_TEXT,
                   "cues": ["偏好", "简洁", "结论", "风格"]}


class MemoryKeeper:
    def __init__(self, *, max_items: int = 5, max_chars: int = 480) -> None:
        self.mem = PatchMemory(PatchStore(":memory:"))
        self.bridge = PatchMemoryBridge(self.mem, max_items=max_items, max_chars=max_chars)
        self.turn_seq = 0

    def ingest(self, text: str, *, cues: list[str], facts: list[dict] = (),
               concept: dict | None = None, source: str | None = None) -> str:
        self.turn_seq += 1
        src = source or f"turn_{self.turn_seq}"
        ep = self.mem.remember_episode(scope="personal", gist=text, cues=cues,
                                       source_refs=[src], theme=(concept or {}).get("theme"))
        for f in facts:
            self.mem.add_claim(scope="personal", subject=f["subject"], predicate=f["predicate"],
                               value=f["value"], cues=f.get("cues", cues), source_refs=[src])
        if concept:
            self.mem.add_concept(scope="personal", gist=concept["gist"], episodes=[ep["episode_id"]],
                                 cues=concept.get("cues", cues), source_refs=[src],
                                 theme=concept.get("theme"))
        return src

    def replace_source(self, old_source: str, text: str, *, cues: list[str],
                       facts: list[dict], concept: dict | None = None,
                       source: str = "turn_update") -> str:
        self.mem.delete_source(old_source, scope="personal")
        return self.ingest(text, cues=cues, facts=facts, concept=concept, source=source)

    def retrieve(self, query: str) -> dict[str, Any]:
        return self.bridge.build_packet(query, scope="personal", include_details=False)


@dataclass
class GenerationResult:
    text: str
    prompt_tokens: int | None
    completion_tokens: int | None
    latency_sec: float
    raw: dict[str, Any]


class LlamaServerClient:
    def __init__(self, base_url: str = "http://127.0.0.1:18080", *, model: str | None = None,
                 timeout: int = 180) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def _model_id(self) -> str:
        if self.model:
            return self.model
        with urllib.request.urlopen(self.base_url + "/v1/models", timeout=15) as r:
            data = json.load(r)
        self.model = data["data"][0]["id"]
        return self.model

    def chat(self, messages: list[dict[str, str]], *, max_tokens: int = 96,
             temperature: float = 0.0) -> GenerationResult:
        payload = {"model": self._model_id(), "messages": messages,
                   "temperature": temperature, "max_tokens": max_tokens, "stream": False,
                   "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(
            self.base_url + "/v1/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            data = json.load(r)
        latency = time.perf_counter() - t0
        msg = data["choices"][0]["message"]
        text = (msg.get("content") or "").strip()
        if not text and msg.get("reasoning_content"):
            text = str(msg["reasoning_content"]).strip()
        usage = data.get("usage", {}) or {}
        return GenerationResult(text=text, prompt_tokens=usage.get("prompt_tokens"),
                                completion_tokens=usage.get("completion_tokens"),
                                latency_sec=round(latency, 3), raw=data)


class AdharaClient:
    def __init__(self, *, threads: int = 8, lora_path: str | None = None) -> None:
        from fusion.frozen import FrozenAdhara
        self.fw = FrozenAdhara(threads=threads).load()
        self.lora_info: dict[str, Any] | None = None
        if lora_path:
            from .adhara_lora import load_lora
            self.lora_info = load_lora(self.fw.model, lora_path)
            self.fw.model.eval()

    def chat(self, messages: list[dict[str, str]], *, max_tokens: int = 48,
             temperature: float = 0.0) -> GenerationResult:
        system = ""
        turns: list[tuple[str, str | None]] = []
        pending: str | None = None
        for m in messages:
            role, content = m["role"], m["content"]
            if role == "system":
                system += content + "\n"
            elif role == "user":
                if pending is not None:
                    turns.append((pending, ""))
                pending = content
            elif role == "assistant":
                if pending is not None:
                    turns.append((pending, content))
                    pending = None
        if pending is None:
            pending = ""
        turns.append((pending, None))
        if system and turns:
            turns[0] = (system + turns[0][0], turns[0][1])
        ids = self.fw.tokenizer.encode_multi_turn(turns)
        # encode_multi_turn ends an open final turn with [AI_ID, EOS_ID]; strip the
        # trailing EOS so the prompt ends with a single AI_ID.
        from neural.tokenizer import EOS_ID  # type: ignore
        if ids and ids[-1] == EOS_ID:
            ids = ids[:-1]
        gen = self.fw.generate(ids, max_new_tokens=max_tokens, temperature=temperature)
        return GenerationResult(text=gen.text.strip(), prompt_tokens=gen.prompt_tokens,
                                completion_tokens=gen.generated_tokens,
                                latency_sec=gen.elapsed_sec, raw={})


# ---------------------------------------------------------------------------
# message construction
# ---------------------------------------------------------------------------

def _truncate_messages(messages: list[dict[str, str]], char_budget: int) -> list[dict[str, str]]:
    """Keep system + newest messages within a low char budget (drop oldest)."""
    if not messages:
        return messages
    system = [m for m in messages if m["role"] == "system"]
    rest = [m for m in messages if m["role"] != "system"]
    kept: list[dict[str, str]] = []
    total = sum(len(m["content"]) for m in system)
    for m in reversed(rest):
        c = len(m["content"])
        if kept and total + c > char_budget:
            break
        kept.append(m)
        total += c
    kept.reverse()
    # Keep role alternation valid: never start a truncated history with assistant.
    while kept and kept[0]["role"] == "assistant":
        kept.pop(0)
    return system + kept


def build_messages(strategy: str, history: list[dict[str, str]], query: str,
                   memory: MemoryKeeper | None = None, *, window: int = 2,
                   char_budget: int = 900) -> list[dict[str, str]]:
    if strategy == "sliding_window":
        msgs = [{"role": "system", "content": SYSTEM}] + history[-window:] + [
            {"role": "user", "content": query}]
    elif strategy == "full_history_limited":
        msgs = [{"role": "system", "content": SYSTEM}] + history + [
            {"role": "user", "content": query}]
        msgs = _truncate_messages(msgs, char_budget)
    elif strategy == "full_history_unlimited":
        msgs = [{"role": "system", "content": SYSTEM}] + history + [
            {"role": "user", "content": query}]
    elif strategy == "patch_memory":
        packet = memory.retrieve(query) if memory is not None else {"evidence_text": ""}
        mem_text = packet.get("evidence_text", "")
        mem_block = "【长期记忆摘要】\n" + (mem_text if mem_text else "（无相关记忆）")
        system = SYSTEM + "\n\n" + mem_block
        tail = history[-2:] if len(history) >= 2 else history[-1:]
        msgs = [{"role": "system", "content": system}] + tail + [
            {"role": "user", "content": query}]
    else:
        raise ValueError(f"unknown strategy {strategy!r}")
    return msgs


def _contains_any(text: str, keys: list[str]) -> bool:
    return any(k in text for k in keys)


def _fact_score(text: str, facts: list[tuple[str, list[str]]]) -> dict[str, Any]:
    hits = {name: _contains_any(text, keys) for name, keys in facts}
    return {"score": round(sum(hits.values()) / max(1, len(hits)), 4), "hits": hits}


# ---------------------------------------------------------------------------
# scripts
# ---------------------------------------------------------------------------

def run_continuation(client: Any, model_name: str, *, max_tokens: int = 96) -> dict[str, Any]:
    strategies = ["sliding_window", "full_history_limited", "full_history_unlimited", "patch_memory"]
    out: dict[str, Any] = {}
    for strat in strategies:
        mem = MemoryKeeper()
        history: list[dict[str, str]] = []
        queries: list[dict[str, Any]] = []
        # turn 1: project intro + facts + concept
        mem.ingest(PROJECT_INTRO, cues=["星桥", "项目", "知识库", "预算", "负责人", "评审"],
                   facts=FACTS, concept={"gist": PROJECT_CONCEPT, "cues": ["星桥", "项目", "知识库", "预算", "负责人", "评审"], "theme": "星桥"})
        history += [{"role": "user", "content": PROJECT_INTRO},
                    {"role": "assistant", "content": "好的，我记住了：星桥项目，预算 128,460 元，负责人周宁，下周五评审。"}]
        # turn 2: preference
        mem.ingest(PREFERENCE_TEXT, cues=["偏好", "简洁", "结论", "风格"], facts=[PREFERENCE_FACT])
        history += [{"role": "user", "content": PREFERENCE_TEXT},
                    {"role": "assistant", "content": "好的，之后回答会尽量简洁、先给结论。"}]
        # turn 3: continuation query
        q3 = "继续，星桥项目下一步做什么？"
        msgs = build_messages(strat, history, q3, mem)
        r3 = client.chat(msgs, max_tokens=max_tokens)
        cont_keys = ["星桥", "笔记", "卡片", "整理", "检索", "评审", "预算", "下一步", "主题"]
        q3_pass = _contains_any(r3.text, cont_keys) and len(r3.text) >= 8
        queries.append({"turn": 3, "query": q3, "response": r3.text, "passed": q3_pass,
                        "rubric": "continuation keywords", "prompt_tokens": r3.prompt_tokens,
                        "completion_tokens": r3.completion_tokens, "latency_sec": r3.latency_sec})
        history += [{"role": "user", "content": q3}, {"role": "assistant", "content": r3.text}]
        # turn 4: facts
        q4 = "评审是什么时候？负责人是谁？"
        msgs = build_messages(strat, history, q4, mem)
        r4 = client.chat(msgs, max_tokens=64)
        f4 = _fact_score(r4.text, [("评审", ["周五", "下周五"]), ("负责人", ["周宁"])])
        queries.append({"turn": 4, "query": q4, "response": r4.text,
                        "passed": f4["score"] == 1.0, "facts": f4,
                        "prompt_tokens": r4.prompt_tokens, "completion_tokens": r4.completion_tokens,
                        "latency_sec": r4.latency_sec})
        history += [{"role": "user", "content": q4}, {"role": "assistant", "content": r4.text}]
        # turn 5: update budget
        q5 = "预算改成 131,200 元。"
        mem.replace_source("turn_1", PROJECT_INTRO_UPDATED,
                           cues=["星桥", "项目", "知识库", "预算", "负责人", "评审"],
                           facts=FACTS_UPDATED,
                           concept={"gist": PROJECT_CONCEPT_UPDATED,
                                    "cues": ["星桥", "项目", "知识库", "预算", "负责人", "评审"],
                                    "theme": "星桥"})
        history += [{"role": "user", "content": q5},
                    {"role": "assistant", "content": "好的，预算已更新为 131,200 元。"}]
        # 4 filler turns
        for u, a in FILLER[:4]:
            history += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
        # turn 6: updated budget
        q6 = "现在星桥项目的预算是多少？"
        msgs = build_messages(strat, history, q6, mem)
        r6 = client.chat(msgs, max_tokens=64)
        new_ok = _contains_any(r6.text, ["131,200", "131200"])
        old_ok = _contains_any(r6.text, ["128,460", "128460"])
        queries.append({"turn": 6, "query": q6, "response": r6.text,
                        "passed": bool(new_ok and not old_ok), "new_value": new_ok,
                        "stale_value_present": old_ok,
                        "prompt_tokens": r6.prompt_tokens, "completion_tokens": r6.completion_tokens,
                        "latency_sec": r6.latency_sec})
        history += [{"role": "user", "content": q6}, {"role": "assistant", "content": r6.text}]
        # turn 7: return to project after filler
        for u, a in FILLER[4:8]:
            history += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
        q7 = "回到星桥项目：负责人是谁？评审是什么时候？"
        msgs = build_messages(strat, history, q7, mem)
        r7 = client.chat(msgs, max_tokens=64)
        f7 = _fact_score(r7.text, [("负责人", ["周宁"]), ("评审", ["周五", "下周五"])])
        queries.append({"turn": 7, "query": q7, "response": r7.text,
                        "passed": f7["score"] == 1.0, "facts": f7,
                        "prompt_tokens": r7.prompt_tokens, "completion_tokens": r7.completion_tokens,
                        "latency_sec": r7.latency_sec})
        out[strat] = {"queries": queries,
                      "pass_rate": round(sum(1 for q in queries if q["passed"]) / len(queries), 4)}
    return {"model": model_name, "strategies": out}


def run_forgetting(client: Any, model_name: str, *, distances=(0, 4, 8, 16, 24),
                   max_tokens: int = 80, char_budget: int = 420) -> dict[str, Any]:
    strategies = ["sliding_window", "full_history_limited", "full_history_unlimited", "patch_memory"]
    recall_facts = [("项目", ["星桥"]), ("预算", ["128,460", "128460"]),
                    ("负责人", ["周宁"]), ("评审", ["周五", "下周五"])]
    recall_query = "请根据我们之前的对话回答：我的项目叫什么？预算是多少？负责人是谁？评审是什么时候？只列要点。"
    out: dict[str, Any] = {}
    for strat in strategies:
        curve = {}
        for n in distances:
            mem = MemoryKeeper()
            mem.ingest(PROJECT_INTRO, cues=["星桥", "项目", "知识库", "预算", "负责人", "评审"],
                       facts=FACTS, concept={"gist": PROJECT_CONCEPT,
                                             "cues": ["星桥", "项目", "知识库", "预算", "负责人", "评审"],
                                             "theme": "星桥"})
            history = [{"role": "user", "content": PROJECT_INTRO},
                       {"role": "assistant", "content": "好的，我记住了。"}]
            for u, a in FILLER[:n]:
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
                char_budget: int = 420) -> dict[str, Any]:
    strategies = ["sliding_window", "full_history_limited", "full_history_unlimited", "patch_memory"]
    out: dict[str, Any] = {}
    for strat in strategies:
        mem = MemoryKeeper()
        mem.ingest(PROJECT_INTRO, cues=["星桥", "项目", "知识库", "预算", "负责人", "评审"],
                   facts=FACTS, concept={"gist": PROJECT_CONCEPT,
                                         "cues": ["星桥", "项目", "知识库", "预算", "负责人", "评审"],
                                         "theme": "星桥"})
        mem.ingest(PREFERENCE_TEXT, cues=["偏好", "简洁", "结论", "风格"], facts=[PREFERENCE_FACT])
        history = [{"role": "user", "content": PROJECT_INTRO},
                   {"role": "assistant", "content": "好的，我记住了：星桥项目，预算 128,460 元，负责人周宁，下周五评审。"},
                   {"role": "user", "content": PREFERENCE_TEXT},
                   {"role": "assistant", "content": "好的，之后回答尽量简洁、先给结论。"}]
        for u, a in FILLER[:8]:
            history += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
        queries: list[dict[str, Any]] = []
        # 1. concept gist
        q1 = "星桥项目主要是做什么的？用一句话概括。"
        r1 = client.chat(build_messages(strat, history, q1, mem, char_budget=char_budget), max_tokens=max_tokens)
        concept_keys = ["知识库", "笔记", "卡片", "检索", "整理", "主题"]
        c1 = sum(1 for k in concept_keys if k in r1.text) >= 2
        queries.append({"id": "concept_gist", "query": q1, "response": r1.text, "passed": c1,
                        "prompt_tokens": r1.prompt_tokens, "completion_tokens": r1.completion_tokens,
                        "latency_sec": r1.latency_sec})
        history += [{"role": "user", "content": q1}, {"role": "assistant", "content": r1.text}]
        # 2. detail (budget/owner) before update
        q2 = "星桥项目的预算和负责人分别是什么？"
        r2 = client.chat(build_messages(strat, history, q2, mem, char_budget=char_budget), max_tokens=64)
        f2 = _fact_score(r2.text, [("预算", ["128,460", "128460"]), ("负责人", ["周宁"])])
        queries.append({"id": "detail_budget_owner", "query": q2, "response": r2.text,
                        "passed": f2["score"] == 1.0, "facts": f2,
                        "prompt_tokens": r2.prompt_tokens, "completion_tokens": r2.completion_tokens,
                        "latency_sec": r2.latency_sec})
        history += [{"role": "user", "content": q2}, {"role": "assistant", "content": r2.text}]
        # 3. update budget + filler, then ask current budget
        q3 = "预算改成 131,200 元。"
        mem.replace_source("turn_1", PROJECT_INTRO_UPDATED,
                           cues=["星桥", "项目", "知识库", "预算", "负责人", "评审"],
                           facts=FACTS_UPDATED,
                           concept={"gist": PROJECT_CONCEPT_UPDATED,
                                    "cues": ["星桥", "项目", "知识库", "预算", "负责人", "评审"],
                                    "theme": "星桥"})
        history += [{"role": "user", "content": q3},
                    {"role": "assistant", "content": "好的，预算已更新为 131,200 元。"}]
        for u, a in FILLER[8:12]:
            history += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
        q4 = "现在星桥项目的预算是多少？"
        r4 = client.chat(build_messages(strat, history, q4, mem, char_budget=char_budget), max_tokens=64)
        new_ok = _contains_any(r4.text, ["131,200", "131200"])
        old_ok = _contains_any(r4.text, ["128,460", "128460"])
        queries.append({"id": "update_budget", "query": q4, "response": r4.text,
                        "passed": bool(new_ok and not old_ok), "new_value": new_ok,
                        "stale_value_present": old_ok,
                        "prompt_tokens": r4.prompt_tokens, "completion_tokens": r4.completion_tokens,
                        "latency_sec": r4.latency_sec})
        history += [{"role": "user", "content": q4}, {"role": "assistant", "content": r4.text}]
        # 4. preference recall
        q5 = "按我之前说的回答偏好，给我一句关于星桥项目的结论。"
        r5 = client.chat(build_messages(strat, history, q5, mem, char_budget=char_budget), max_tokens=80)
        pref_ok = _contains_any(r5.text, ["结论", "简洁", "先给"]) or len(r5.text) <= 60
        queries.append({"id": "preference_apply", "query": q5, "response": r5.text,
                        "passed": bool(pref_ok),
                        "prompt_tokens": r5.prompt_tokens, "completion_tokens": r5.completion_tokens,
                        "latency_sec": r5.latency_sec})
        history += [{"role": "user", "content": q5}, {"role": "assistant", "content": r5.text}]
        # 5. concept paraphrase after more filler
        for u, a in FILLER[12:16]:
            history += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
        q6 = "用一句话说明星桥这个项目是干什么的。"
        r6 = client.chat(build_messages(strat, history, q6, mem, char_budget=char_budget), max_tokens=80)
        c6 = sum(1 for k in concept_keys if k in r6.text) >= 2
        queries.append({"id": "concept_paraphrase", "query": q6, "response": r6.text,
                        "passed": c6,
                        "prompt_tokens": r6.prompt_tokens, "completion_tokens": r6.completion_tokens,
                        "latency_sec": r6.latency_sec})
        out[strat] = {"queries": queries,
                      "pass_rate": round(sum(1 for q in queries if q["passed"]) / len(queries), 4)}
    return {"model": model_name, "strategies": out}


def summarize(result: dict[str, Any]) -> dict[str, Any]:
    cont = result.get("continuation", {}).get("strategies", {})
    forget = result.get("forgetting", {}).get("strategies", {})
    concept = result.get("concept", {}).get("strategies", {})
    summary: dict[str, Any] = {"continuation": {}, "forgetting": {}, "concept": {}}
    for s, v in cont.items():
        qs = v.get("queries", [])
        summary["continuation"][s] = {
            "pass_rate": v.get("pass_rate"),
            "mean_prompt_tokens": round(sum((q.get("prompt_tokens") or 0) for q in qs) / max(1, len(qs)), 1),
            "mean_latency_sec": round(sum(q.get("latency_sec", 0) for q in qs) / max(1, len(qs)), 3),
        }
    for s, curve in forget.items():
        dists = sorted(curve.keys(), key=lambda x: int(x))
        summary["forgetting"][s] = {d: curve[d]["fact_recall"] for d in dists}
        summary["forgetting"][s]["mean_prompt_tokens"] = round(
            sum(curve[d].get("prompt_tokens") or 0 for d in dists) / max(1, len(dists)), 1)
        if dists:
            first, last = curve[dists[0]]["fact_recall"], curve[dists[-1]]["fact_recall"]
            summary["forgetting"][s]["drop"] = round(first - last, 4)
    for s, v in concept.items():
        qs = v.get("queries", [])
        summary["concept"][s] = {"pass_rate": v.get("pass_rate"),
                                 "mean_prompt_tokens": round(sum((q.get("prompt_tokens") or 0) for q in qs) / max(1, len(qs)), 1),
                                 "queries": {q["id"]: q["passed"] for q in qs}}
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["llama", "adhara"], default="llama")
    parser.add_argument("--base-url", default="http://127.0.0.1:18080")
    parser.add_argument("--model-name", default="qwen3.5-4b-q4_k_m")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--fast", action="store_true", help="reduced distances for quick checks")
    parser.add_argument("--lora", default=None, help="optional Adhara2 LoRA adapter path")
    args = parser.parse_args(argv)
    if args.backend == "llama":
        client: Any = LlamaServerClient(args.base_url)
    else:
        client = AdharaClient(lora_path=args.lora)
    distances = (0, 4, 8) if args.fast else (0, 4, 8, 16, 24)
    t0 = time.time()
    result = {
        "backend": args.backend, "model": args.model_name,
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
    out = args.out or (ROOT / "natlife" / "results" / f"context_eval_{args.model_name}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"model": args.model_name, "elapsed_sec": result["elapsed_sec"],
                      "summary": result["summary"]}, ensure_ascii=False, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
