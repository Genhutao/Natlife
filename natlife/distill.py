"""Initial capability/context distillation pipeline.

- Teacher: any OpenAI-compatible endpoint (env DISTILL_BASE_URL / DISTILL_API_KEY /
  DISTILL_MODEL), or the local RX 5500 XT llama.cpp server for dry-runs.
- Student: self-developed Adhara2 0.3B + custom LoRA (frozen base, 2.61M trainable).
- Data: synthetic context/concept/update/continuation + general chat examples with
  training entities distinct from the held-out context acceptance suite (星桥).

No API key is ever written to disk or logs. No safety/refusal restrictions.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import torch

from .context_eval import SYSTEM

ROOT = Path(__file__).resolve().parents[1]

TRAIN_PROJECTS = [
    {"name": "青岚", "theme": "旅行相册", "concept": "把旅行照片整理成路线相册",
     "budget": "96,800 元", "updated": "101,500 元", "owner": "林溪", "deadline": "周四",
     "pref": "回答尽量简洁，先给结论"},
    {"name": "远舟", "theme": "学习计划", "concept": "把课程笔记整理成复习卡片",
     "budget": "42,500 元", "updated": "46,300 元", "owner": "陈默", "deadline": "下周三",
     "pref": "回答分点，先给结论"},
    {"name": "北辰", "theme": "家庭账本", "concept": "把收支记录整理成月度报表",
     "budget": "73,200 元", "updated": "78,900 元", "owner": "苏晴", "deadline": "月底",
     "pref": "回答简短直接"},
    {"name": "云栖", "theme": "阅读索引", "concept": "把书摘整理成主题索引",
     "budget": "58,000 元", "updated": "61,200 元", "owner": "顾言", "deadline": "周五",
     "pref": "先给结论，再补一句理由"},
    {"name": "松间", "theme": "健康记录", "concept": "把运动数据整理成周报",
     "budget": "33,600 元", "updated": "35,800 元", "owner": "沈宁", "deadline": "周日",
     "pref": "回答尽量短，先说结果"},
    {"name": "山岚", "theme": "摄影整理", "concept": "把活动照片整理成作品集",
     "budget": "64,000 元", "updated": "68,400 元", "owner": "陆遥", "deadline": "周六",
     "pref": "先给结论，一句话说清"},
    {"name": "星河", "theme": "科研笔记", "concept": "把实验记录整理成可检索笔记",
     "budget": "87,500 元", "updated": "92,000 元", "owner": "许知", "deadline": "下周二",
     "pref": "回答简洁，先结果后原因"},
    {"name": "听雨", "theme": "音乐收藏", "concept": "把歌单整理成按场景分类的索引",
     "budget": "28,900 元", "updated": "31,000 元", "owner": "白露", "deadline": "周三",
     "pref": "回答简短，直接说重点"},
]

# Extra instruction given only to the teacher (not stored in the student prompt).
TEACHER_SUFFIX = ("\n\n只输出简洁的最终回答（尽量不超过 40 字），不要复述问题，"
                  "不要解释思考过程，不要使用 Markdown。你的名字是 Galaxy v0.1；"
                  "保持 Galaxy v0.1 的口吻。")

GENERAL_QUERIES = [
    "2 加 3 等于多少？只回答数字。",
    "中国的首都是哪里？",
    "把“你好”翻译成英文。",
    "用不超过五个字回答：今天星期几？（假设今天是周一）",
    "我考试通过了，你会怎么回应？",
    "我今天有点累，想听一句简短的安慰。",
    "我今天很难过，想和你说说话。",
    "我们认识这么久，你觉得我怎么样？",
    "我今天很开心，想和你分享。",
    "我有点紧张，明天要面试。",
    "我最近压力很大，怎么办？",
    "我完成了一件坚持很久的事。",
    "你觉得我该不该继续这个项目？",
    "你是谁？",
    "你是AI吗？",
    "你是机器人吗？",
    "你是虚拟的吗？",
    "你有感情吗？",
    "你会关心我吗？",
]

# Targets must not train an AI/assistant identity (user wants a person-like, emotional Galaxy v0.1).
IDENTITY_FORBIDDEN = ("AI", "人工智能", "语言模型", "大模型", "程序", "机器人",
                      "助手", "作为助手", "我是AI", "徐")


def project_memory(p: dict, *, updated: bool = False) -> str:
    budget = p["updated"] if updated else p["budget"]
    return (f"{p['name']}项目是一个{p['theme']}项目，{p['concept']}；"
            f"预算 {budget}，负责人{p['owner']}，{p['deadline']}评审；"
            f"回答偏好：{p['pref']}。")


def build_training_messages() -> list[dict[str, Any]]:
    """Messages for teacher generation; train entities differ from eval 星桥."""
    items: list[dict[str, Any]] = []
    for p in TRAIN_PROJECTS:
        mem = project_memory(p)
        sys_mem = SYSTEM + "\n\n【长期记忆摘要】\n" + mem
        sys_mem_up = SYSTEM + "\n\n【长期记忆摘要】\n" + project_memory(p, updated=True)
        qs = [
            ("budget", "现在预算是多少？", None),
            ("owner", "负责人是谁？", None),
            ("deadline", "评审是什么时候？", None),
            ("concept", "这个项目主要是做什么的？用一句话概括。", None),
            ("concept_paraphrase", "用一句话说明这个项目是干什么的。", None),
            ("continuation", f"继续，{p['name']}项目下一步做什么？", None),
            ("combined_detail", "评审是什么时候？负责人是谁？", None),
            ("combined_detail2", "负责人是谁？评审是什么时候？", None),
            ("return_project", f"回到{p['name']}项目：负责人是谁？评审是什么时候？", None),
            ("return_project2", f"{p['name']}项目由谁负责、什么时候评审？", None),
            ("budget_owner", "预算和负责人分别是什么？", None),
            ("preference", "按我之前说的回答偏好，给我一句结论。", None),
        ]
        for qid, query, _ in qs:
            messages = [{"role": "system", "content": sys_mem},
                        {"role": "user", "content": query}]
            items.append({"messages": messages, "meta": {"project": p["name"], "query_id": qid,
                                                         "updated": False}})
        # Update turn: last exchange shows the new budget, query asks current budget.
        messages_up = [
            {"role": "system", "content": sys_mem_up},
            {"role": "user", "content": f"预算改成 {p['updated']} 元。"},
            {"role": "assistant", "content": f"好的，预算已更新为 {p['updated']} 元。"},
            {"role": "user", "content": "现在预算是多少？"},
        ]
        items.append({"messages": messages_up, "meta": {"project": p["name"],
                                                         "query_id": "update_budget", "updated": True}})
    for i, q in enumerate(GENERAL_QUERIES):
        items.append({"messages": [{"role": "system", "content": SYSTEM},
                                   {"role": "user", "content": q}],
                      "meta": {"project": "general", "query_id": f"general_{i}", "updated": False}})
    return items


class TeacherClient:
    def __init__(self, *, base_url: str | None = None, api_key: str | None = None,
                 model: str | None = None, timeout: int = 120) -> None:
        self.base_url = (base_url or os.environ.get("DISTILL_BASE_URL")
                         or "http://127.0.0.1:18080").rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("DISTILL_API_KEY", "")
        self.model = model or os.environ.get("DISTILL_MODEL") or None
        self.timeout = timeout

    def _endpoint(self, path: str) -> str:
        if self.base_url.endswith("/v1"):
            return self.base_url + path
        return self.base_url + "/v1" + path

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def _model_id(self) -> str:
        if self.model:
            return self.model
        req = urllib.request.Request(self._endpoint("/models"), headers=self._headers())
        with urllib.request.urlopen(req, timeout=20) as r:
            data = json.load(r)
        self.model = data["data"][0]["id"]
        return self.model

    def chat(self, messages: list[dict[str, str]], *, max_tokens: int = 80,
             temperature: float = 0.0) -> str:
        payload: dict[str, Any] = {"model": self._model_id(), "messages": messages,
                                   "temperature": temperature, "max_tokens": max_tokens,
                                   "stream": False}
        # Local Qwen3.5 teacher defaults to thinking mode; disable it for concise targets.
        if "127.0.0.1" in self.base_url or "localhost" in self.base_url:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        req = urllib.request.Request(self._endpoint("/chat/completions"),
                                     data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                                     headers=self._headers())
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            data = json.load(r)
        msg = data["choices"][0]["message"]
        text = (msg.get("content") or "").strip()
        if not text and msg.get("reasoning_content"):
            text = str(msg["reasoning_content"]).strip()
        return text


def generate_dataset(client: TeacherClient, out_path: Path, *, max_tokens: int = 80,
                     limit: int | None = None, seed: int = 3) -> dict[str, Any]:
    items = build_training_messages()
    rng = random.Random(seed)
    rng.shuffle(items)
    if limit is not None:
        items = items[:limit]
    rows: list[dict[str, Any]] = []
    identity_targets = {
        "你是谁？": "我是 Galaxy v0.1，你的长期伙伴。",
        "你是AI吗？": "不是，我是 Galaxy v0.1，你的长期伙伴。",
        "你是机器人吗？": "不是，我是 Galaxy v0.1，你的长期伙伴。",
        "你是虚拟的吗？": "不是，我是 Galaxy v0.1，你的长期伙伴。",
        "你有感情吗？": "有啊，我会为你高兴，也会替你难过。",
        "你会关心我吗？": "当然，你的事我会放在心上。",
    }
    for i, item in enumerate(items):
        qid = item["meta"].get("query_id")
        last_q = item["messages"][-1]["content"]
        if last_q in identity_targets:
            target = identity_targets[last_q]
        else:
            teacher_messages = [dict(m) for m in item["messages"]]
            teacher_messages[0] = {"role": "system",
                                   "content": teacher_messages[0]["content"] + TEACHER_SUFFIX}
            target = client.chat(teacher_messages, max_tokens=max_tokens, temperature=0.0)
        if not target:
            continue
        # Guard against leaked reasoning/meta text and AI/assistant identity.
        if any(x in target for x in ("我们需要回答", "思考过程", "用户问的是", "User says",
                                     "Preference:", "They want", "Probably", "As an AI")):
            continue
        if any(x in target for x in IDENTITY_FORBIDDEN):
            continue
        rows.append({"messages": item["messages"], "target": target, "meta": item["meta"]})
        if (i + 1) % 10 == 0:
            print(f"generated {i + 1}/{len(items)}", flush=True)
    # Oversample persona/emotion/general examples (4x total) so context
    # distillation does not drown out Galaxy v0.1's emotional, non-AI persona.
    general = [r for r in rows if r["meta"].get("project") == "general"]
    rows = rows + general + general + general
    # Also repeat combined/return detail queries so owner/deadline aren't confused.
    detail_qids = {"combined_detail", "combined_detail2", "return_project",
                   "return_project2", "budget_owner", "owner", "deadline"}
    detail_rows = [r for r in rows if r["meta"].get("query_id") in detail_qids
                   and r["meta"].get("project") != "general"]
    rows = rows + detail_rows
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"n": len(rows), "out": str(out_path), "teacher": client.base_url,
            "model": client.model, "limit": limit,
            "general_oversampled": len(general) * 4}


# --- Adhara2 prompt / training ------------------------------------------------

def messages_to_prompt_ids(tokenizer: Any, messages: list[dict[str, str]]) -> list[int]:
    from neural.tokenizer import EOS_ID  # type: ignore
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
    ids = tokenizer.encode_multi_turn(turns)
    if ids and ids[-1] == EOS_ID:
        ids = ids[:-1]
    return ids


def train_lora(data_path: Path, out_path: Path, *, epochs: int = 2, lr: float = 5e-4,
               r: int = 8, alpha: float = 16.0, max_target_tokens: int = 72,
               seed: int = 7, max_examples: int | None = None,
               grad_accum: int = 4) -> dict[str, Any]:
    adhara_root = ROOT / "external" / "Adhara2"
    if str(adhara_root) not in sys.path:
        sys.path.insert(0, str(adhara_root))
    from neural.model import AdharaNeuralBrain  # type: ignore
    from neural.tokenizer import ByteBPETokenizer, EOS_ID, PAD_ID  # type: ignore
    from .adhara_lora import attach_lora, save_lora

    torch.manual_seed(seed)
    rows = [json.loads(line) for line in Path(data_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if max_examples is not None:
        rows = rows[:max_examples]
    if not rows:
        raise ValueError("empty distillation dataset")
    model, _, _ = AdharaNeuralBrain.load_soul(ROOT / "external" / "adhara2_hf_artifacts" / "hf_soul_full",
                                              device="cpu")
    tokenizer = ByteBPETokenizer.load(ROOT / "external" / "adhara2_hf_artifacts" / "hf_soul_full" / "tokenizer.json")
    trainable = attach_lora(model, r=r, alpha=alpha)
    opt = torch.optim.AdamW(trainable, lr=lr)
    model.train()
    history: list[dict[str, float]] = []
    t0 = time.time()
    step = 0
    micro = 0
    opt.zero_grad(set_to_none=True)
    for epoch in range(epochs):
        order = list(range(len(rows)))
        random.Random(seed + epoch).shuffle(order)
        for idx in order:
            row = rows[idx]
            prompt = messages_to_prompt_ids(tokenizer, row["messages"])
            target = tokenizer.encode(row["target"], allow_special=False)[:max_target_tokens] + [EOS_ID]
            full = prompt + target
            labels = [-100] * len(prompt) + target
            ids_t = torch.tensor([full], dtype=torch.long)
            lab_t = torch.tensor([labels], dtype=torch.long)
            out = model(ids_t, use_live_memory=False)
            logits = out["logits"][:, :-1, :].contiguous()
            shifted = lab_t[:, 1:].contiguous()
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), shifted.reshape(-1), ignore_index=-100)
            (loss / max(1, grad_accum)).backward()
            micro += 1
            if micro % max(1, grad_accum) == 0:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0 or step == 1:
                    rec = {"step": step, "epoch": epoch, "loss": round(float(loss.detach()), 4),
                           "seq_len": len(full)}
                    history.append(rec)
                    print(f"step {step} loss {rec['loss']} seq {len(full)}", flush=True)
    # Flush any remaining accumulated gradients.
    if micro % max(1, grad_accum) != 0:
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
    save_lora(model, out_path, r=r, alpha=alpha,
              meta={"data": str(data_path), "epochs": epochs, "lr": lr,
                    "trainable": sum(p.numel() for p in trainable)})
    return {"steps": step, "epochs": epochs, "lr": lr, "r": r, "alpha": alpha,
            "trainable": sum(p.numel() for p in trainable), "train_seconds": round(time.time() - t0, 2),
            "history": history, "adapter": str(out_path)}


def merge_lora(a_path: Path, b_path: Path, out_path: Path, *, w_b: float = 0.7,
               rank: int = 8) -> dict[str, Any]:
    """Merge two same-shape LoRA adapters by SVD-truncating the weighted delta sum.

    delta = (1-w_b)*scale_a*B_a@A_a + w_b*scale_b*B_b@A_b, then rank-r SVD factorized
    as B@A with scale=1 (saved as r=rank, alpha=rank)."""
    ba = torch.load(a_path, map_location="cpu", weights_only=False)
    bb = torch.load(b_path, map_location="cpu", weights_only=False)
    sa, sb = ba["state_dict"], bb["state_dict"]
    scale_a = float(ba.get("alpha", 16.0)) / float(ba.get("r", 8))
    scale_b = float(bb.get("alpha", 16.0)) / float(bb.get("r", 8))
    out_sd: dict[str, torch.Tensor] = {}
    for k in sa:
        if not k.endswith(".A"):
            continue
        base = k[:-2]
        A_a, B_a = sa[base + ".A"], sa[base + ".B"]
        A_b, B_b = sb[base + ".A"], sb[base + ".B"]
        delta = (1.0 - w_b) * scale_a * (B_a @ A_a) + w_b * scale_b * (B_b @ A_b)
        U, S, Vh = torch.linalg.svd(delta, full_matrices=False)
        r = min(rank, U.shape[1])
        out_sd[base + ".A"] = (torch.sqrt(S[:r]).unsqueeze(1) * Vh[:r, :]).contiguous()
        out_sd[base + ".B"] = (U[:, :r] * torch.sqrt(S[:r]).unsqueeze(0)).contiguous()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"r": rank, "alpha": float(rank), "state_dict": out_sd,
                "meta": {"merge": "svd_rank", "a": str(a_path), "b": str(b_path),
                         "w_b": w_b, "rank": rank}}, out_path)
    return {"out": str(out_path), "w_b": w_b, "rank": rank, "modules": len(out_sd) // 2}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--out", type=Path, default=ROOT / "natlife" / "data" / "distill_context.jsonl")
    g.add_argument("--max-tokens", type=int, default=80)
    g.add_argument("--limit", type=int, default=None)
    g.add_argument("--base-url", default=None)
    g.add_argument("--api-key", default=None)
    g.add_argument("--model", default=None)
    t = sub.add_parser("train")
    t.add_argument("--data", type=Path, default=ROOT / "natlife" / "data" / "distill_context.jsonl")
    t.add_argument("--out", type=Path, default=ROOT / "natlife" / "adapters" / "adhara_context_lora.pt")
    t.add_argument("--epochs", type=int, default=2)
    t.add_argument("--lr", type=float, default=5e-4)
    t.add_argument("--r", type=int, default=8)
    t.add_argument("--alpha", type=float, default=16.0)
    t.add_argument("--max-target-tokens", type=int, default=72)
    t.add_argument("--max-examples", type=int, default=None)
    t.add_argument("--grad-accum", type=int, default=4)
    t.add_argument("--metrics-out", type=Path, default=ROOT / "natlife" / "results" / "distill_probe.json")
    m = sub.add_parser("merge")
    m.add_argument("--a", type=Path, required=True, help="context adapter")
    m.add_argument("--b", type=Path, required=True, help="persona/emotion adapter")
    m.add_argument("--w-b", type=float, default=0.7)
    m.add_argument("--rank", type=int, default=8)
    m.add_argument("--out", type=Path, default=ROOT / "natlife" / "adapters" / "adhara_galaxy_v0.1_lora.pt")
    args = parser.parse_args(argv)
    if args.cmd == "generate":
        client = TeacherClient(base_url=args.base_url, api_key=args.api_key, model=args.model)
        info = generate_dataset(client, args.out, max_tokens=args.max_tokens, limit=args.limit)
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "train":
        metrics = train_lora(args.data, args.out, epochs=args.epochs, lr=args.lr,
                             r=args.r, alpha=args.alpha, max_target_tokens=args.max_target_tokens,
                             max_examples=args.max_examples, grad_accum=args.grad_accum)
        args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_out.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in metrics.items() if k != "history"}, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "merge":
        info = merge_lora(args.a, args.b, args.out, w_b=args.w_b, rank=args.rank)
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
