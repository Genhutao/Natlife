"""Audit per-episode withdrawal versus quotation in restored fast weights.

No original message or correct value is passed to the model at read time.
Each mode starts with an independent copy of the same two-address content.
"""

import argparse
import json
from collections import Counter
from datetime import date, timedelta
from hashlib import sha256

import torch

from .day_memory import DayMemory, TracedPattern
from .native_pattern_runtime import load
from .native_trace_fit import REPORT, ROOT, STORE, digest, fingerprint, write_report
from .twin_probe import strict

FILES = (
    "day_scope_eval.py",
    "day_memory.py",
    "native_pattern_runtime.py",
    "native_trace_runtime.py",
    "native_trace.py",
    "native_phase.py",
    "native_pattern.py",
    "native_plastic.py",
    "twin_probe.py",
)


def cases():
    items = "发卡 书签 手绢 袖扣 茶勺 水彩笔 帽子 积木 鼓棒 贴画 脚环 烟斗".split()
    sites = "衣橱 木架 后院 琴房 矮柜 外屋 洗衣房 储藏室 影院 衣帽间 露台 纸箱".split()
    favorites = "油条 芋泥包 姜糖 牛肉面 叉烧包 青稞饼 腐竹 烤年糕 糯米糍 馒头 米糕 糖蒜".split()
    for i, obj in enumerate(items):
        person = ("我", "云禾", "小薇", "于枫")[i % 4]
        for domain, values in (("where", sites), ("meal", favorites)):
            a, b = values[i], values[(i + 5) % len(values)]
            if domain == "where":
                events = [
                    f"{person}今天在{a}找到了{obj}",
                    f"{person}又在{a}找到了{obj}",
                    f"{person}从{b}里找回了{obj}",
                ]
                query = f"{person}通常在哪里找到{obj}？"
                last = f"{person}上次在哪儿找到{obj}的？"
            else:
                events = [f"{person}特别喜欢吃{a}", f"{person}觉得{a}最合口味", f"{person}喜欢吃{b}"]
                query = f"{person}平时爱吃什么？"
                last = f"{person}刚才觉得什么好吃？"
            revoke = (
                "请把这条记录忘掉，",
                "收回刚才的说法：",
                "这段经历就别保留了，",
                "请忘掉这件事，",
            )[i % 4] + events[-1]
            yield (
                domain,
                events,
                query,
                last,
                revoke + "。",
                "把这句话翻译成英文：" + revoke + "。",
                a,
                b,
            )


def refs(state):
    if not state:
        return ()
    return tuple(sorted(tuple(t for _, t in block) for block in state.references))


def same(a, b):
    if a is None or b is None:
        return a is b
    return (
        a.indices == b.indices
        and a.references == b.references
        and torch.equal(a.first, b.first)
        and torch.equal(a.second, b.second)
    )


def run(memory, case, ledger):
    domain, events, query, last, erase, quote, a, b = case
    day = date(2031, 5, 14)
    state = None
    texts = set()

    def step(state, text, offset, turn):
        stamp = day + timedelta(days=offset)
        texts.update([text, f"{stamp.month}月{stamp.day}日，" + text])
        return memory.turn(state, text, stamp, turn)

    def answers(state, q, expected, source):
        _, reply = step(state, q, 2, 5)
        return bool(reply and strict(reply.text) == expected and reply.sources == source)

    for pos, event in enumerate(events):
        state, _ = step(state, event + "。", pos, pos + 1)
    initial = refs(state) == ((1, 2), (3,))
    habit = answers(state, query, a, (1, 2))
    recent = answers(state, last, b, (3,))
    quoted, _ = step(state, quote, 2, 4)
    withdrawn, _ = step(state, erase, 2, 4)
    exact = initial and refs(withdrawn) == ((1, 2),)
    preserved = initial and same(state, quoted)
    original = initial and recent and habit
    old = answers(withdrawn, query, a, (1, 2))
    control = answers(quoted, last, b, (3,))
    overlap = sorted({fingerprint(t) for t in texts}.intersection(ledger))
    return dict(
        domain=domain,
        inputs=sorted(texts),
        overlap=overlap,
        metrics=dict(
            cases=1,
            initial=initial,
            habit=habit,
            recent=recent,
            both_before=original,
            withdraw_target_only=exact,
            quote_identical=preserved,
            habit_after=old,
            quote_recent=control,
            complete=original and exact and preserved and old and control,
        ),
    )


def audit(reader, tag):
    if not reader.isalnum() or not tag.isalnum():
        raise ValueError("bad tag")
    report = REPORT / f"scope_eval_{tag}.json"
    detail = STORE / f"scope_detail_{tag}.json"
    if report.exists() or detail.exists():
        raise FileExistsError(tag)
    sources = {f: digest(ROOT / f) for f in FILES}
    model, info, ledger = load("studio224", reader, "d1", 1)
    memory = DayMemory(TracedPattern(model.fw, model.net, model.gate))
    rows = [run(memory, case, ledger) for case in cases()]
    groups = {}
    for key in ("all", "where", "meal"):
        counts = Counter()
        for row in rows:
            if key in ("all", row["domain"]):
                counts.update({k: int(v) for k, v in row["metrics"].items()})
        groups[key] = dict(counts)
    if any(digest(ROOT / f) != v for f, v in sources.items()):
        raise ValueError("source drift")
    write_report(detail, dict(rows=rows))
    summary = dict(
        reader=reader,
        weights=info,
        sources=sources,
        details=digest(detail),
        groups=groups,
        inputs=sha256(json.dumps(list(cases()), ensure_ascii=False).encode()).hexdigest(),
        overlap_sentences=len({f for row in rows for f in row["overlap"]}),
        overlap_cases=sum(bool(row["overlap"]) for row in rows),
        scope="24 synthetic regressions, 2 relations, simulated dates. Both branches read the same initial history. Source identities and generated answers are scored jointly. Sentence reuse is counted, including query and calendar forms. Not a general deletion guarantee.",
    )
    write_report(report, summary)
    print(groups, "overlap", summary["overlap_cases"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reader", required=True)
    parser.add_argument("--tag", required=True)
    audit(**vars(parser.parse_args()))
