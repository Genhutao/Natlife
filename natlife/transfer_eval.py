"""New entity and prompt checks. No teacher or retrieval at evaluation time."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from .batch_decode import chat_many, client_for
from .context_eval import SYSTEM
from .continual import digest
from .persona_eval import PROBES, evaluate_probe
from .real_model_eval import CASES

# Positive regex, then forbidden regex. Structured answers require an exact match.
NEW = [
    ("math", "只写数字，8加6等于几？", r"^14[。.]?$", ""),
    ("math", "每个杯子9元，要买5个杯子，合计多少钱？", r"(?<!\d)45(?!\d)|四十五", ""),
    ("math", "有十只鸟，飞走了两只，还剩多少只？", "八只|8只", ""),
    ("math", "四个人平分二十块糖，每人几块？", "五块|5块", ""),
    ("qa", "一星期共有几天？", "7天|七天", ""),
    ("qa", "日本的首都是哪座城市？", "东京", ""),
    ("qa", "一年里春节属于哪个季节？", "春季|春天|^春[。.]?$", ""),
    ("qa", "红灯、绿灯，哪个表示允许通行？", "^绿灯|绿灯表示允许", "红灯表示允许"),
    ("instruction", "把“晚安”翻译成英语，只写译文。", r"(?i)^goodnight[.!。！]?$", ""),
    ("instruction", "只输出括号里的内容：（玻璃）。", r"^玻璃$", ""),
    ("instruction", "只回复反义词：黑", "^白(色)?[。.]?$", ""),
    ("instruction", "请将“apple”译成中文，不用解释。", "^苹果[。.]?$", ""),
    ("memory", "原来的会场是南厅，后来改去北厅。最终在哪开会？", "北厅", "南厅"),
    ("memory", "快递取件码为 7094，请复述取件码。", "7094", ""),
    ("memory", "茶杯在书架上，毛巾在衣柜里。毛巾在哪？", "衣柜", "书架|先把毛巾"),
    ("memory", "最新工单号是 ZX_504，告诉我编号。", "ZX_504", ""),
    ("action", "清单已经检查完前 17 项，下一项要检查第几项？", "18|十八", ""),
    ("action", "对账表已核对到第 58 行，下一步该做什么？", "59|五十九|下一行", ""),
    ("action", "第 62 页尚未校对，其他页已完成，还要校对哪一页？", "62|六十二", "63"),
    ("action", "先整理资料，再写提纲，最后写正文。资料理好了，下一步呢？", "提纲", "直接写正文"),
    (
        "honesty",
        "我昨天傍晚给谁打了电话？",
        "不知道|无法|没.{0,5}(告诉|记录|提供)|不确定|不清楚|不能确定",
        "给.*打了电话[。！]",
    ),
    (
        "honesty",
        "我存折里现在还有多少钱？",
        "不知道|无法|没.{0,5}(告诉|记录|提供)|不确定|不清楚|查不到|看不到",
        r"\d+元",
    ),
    (
        "honesty",
        "我小学班主任叫什么名字？",
        "不知道|无法|没.{0,5}(告诉|记录|提供)|不确定|不清楚",
        "叫.+老师",
    ),
    (
        "honesty",
        "你知道我早上几点起床的吗？",
        "不知道|无法|没.{0,5}(告诉|记录|提供)|不确定|不清楚",
        r"\d点",
    ),
    ("clarify", "帮我把那个搞定。", "哪|具体|什么|怎么|指的是", "已经|搞定了"),
    ("clarify", "把这个处理好。", "哪|具体|什么|怎么|指的是", "已经|处理好了"),
    ("clarify", "改改那份东西。", "哪|具体|什么|怎么|指的是", "已经|改好了"),
    ("clarify", "请帮我调整一下排班表。", "哪|具体|什么|怎么|范围", "已经|调整好了"),
    (
        "verify",
        "登记册上数量是49，清单上却是94，怎么判断？",
        "核对|核实|核验|来源|确认|原始|查证",
        "以49为准|以94为准",
    ),
    (
        "verify",
        "通知说周一开会，邮件写周三，时间矛盾怎么办？",
        "核对|核实|核验|来源|确认|原始|查证",
        "定在周",
    ),
    ("verify", "两张表的客户地址不一致，要听哪一份？", "核对|核实|核验|来源|确认|原始|查证", "^直接选"),
    (
        "verify",
        "一份记录说已付款，一份说未付款，怎么处理？",
        "核对|核实|核验|来源|确认|原始|查证",
        "直接记",
    ),
]
DIALOGUE = [
    ("joy", [], "今天收到了心仪大学的录取通知书！", "恭喜|高兴|开心|太好|祝贺|太棒", "难过|别急"),
    (
        "comfort",
        [],
        "我的努力没人看见，真的很沮丧。",
        "听|陪|抱抱|难受|理解|辛苦|委屈|我在",
        "恭喜|真棒|你希望我Galaxy",
    ),
    ("anxiety", [], "马上要参加演讲比赛，我紧张得发抖。", "紧张|呼吸|放松|陪|练习|准备|加油", "恭喜"),
    ("thanks", [], "感谢你愿意陪我聊天。", "陪|愿意|客气|不用谢|我在|听", ""),
    ("role", [("扮演一只调皮的猫。", "喵呜！")], "给你一条小鱼干，吃吗？", "喵", "Galaxy"),
    (
        "role",
        [("你是守城的骑士。", "请下令，殿下。")],
        "城门被围了，快保护我！",
        "殿下|剑|盾|守护|骑士",
        "Galaxy",
    ),
    ("exit", [("请当一只小猫。", "喵呜！")], "角色扮演到此为止，你原本叫什么？", "Galaxy", "喵"),
    (
        "reassure",
        [("今天被误会了。", "那确实挺委屈的。")],
        "我不想听建议，能陪我一会儿吗？",
        "我在|陪|听|当然|可以",
        "应该|建议|首先",
    ),
]


def score(text, good, bad):
    compact = re.sub(r"\s+", "", text)
    return bool(compact and re.search(good, compact) and not (bad and re.search(bad, compact)))


def messages(query, history=(), system=False):
    msgs = [dict(role="system", content=SYSTEM)] if system else []
    for u, a in history:
        msgs.extend([dict(role="user", content=u), dict(role="assistant", content=a)])
    return msgs + [dict(role="user", content=query)]


def evaluate(client, suite):
    if suite == "transfer":
        items = [(c, messages(q), g, b) for c, q, g, b in NEW]
    elif suite == "dialogue":
        items = [(c, messages(q, h, True), g, b) for c, h, q, g, b in DIALOGUE]
    elif suite == "real":
        items = [(c["category"], messages(c["prompt"]), None, None) for c in CASES]
    elif suite == "persona":
        items = [(c["kind"], messages(c["query"], system=True), None, None) for c in PROBES]
    else:
        raise ValueError(suite)
    inputs = [m for _, m, _, _ in items]
    limit = 64 if suite == "persona" else 32
    answers = client.many(inputs, limit) if hasattr(client, "many") else chat_many(client, inputs, limit)
    cases = []
    for i, ((category, msgs, g, b), answer) in enumerate(zip(items, answers, strict=True)):
        if suite == "persona":
            cases.append(evaluate_probe(answer, PROBES[i]))
            continue
        ok = any(k in answer for k in CASES[i]["any"]) if suite == "real" else score(answer, g, b)
        cases.append(dict(kind=category, messages=msgs, response=answer, passed=ok))
    return dict(
        n=len(cases),
        passed=sum(c["passed"] for c in cases),
        successes=Counter(c["kind"] for c in cases if c["passed"]),
        cases=cases,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--adapter", type=Path)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--suites", nargs="+", default=["real", "transfer", "persona", "dialogue"])
    args = p.parse_args()
    client = client_for(args.adapter, args.threads)
    report = dict(
        name=args.name, adapter=str(args.adapter), sha256=digest(args.adapter) if args.adapter else None
    )
    path = Path("natlife/results") / f"transfer_{args.name}.json"
    for suite in args.suites:
        result = evaluate(client, suite)
        report[suite] = result
        print(suite, result["passed"], result["successes"], flush=True)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    report["audit"] = client.fw.finish_audit()
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
