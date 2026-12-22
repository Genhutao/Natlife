"""Paired v1/v2 audit on fresh, held-out expressions, distinct from development."""

import argparse
from hashlib import sha256
import json
import re

import torch

from .event_salience import BUDGET, CHECKPOINT, MEMORY, EventSelector
from .event_salience_eval import OUTPUT, audit
from .event_salience_v2 import CHECKPOINT_V2, EventSelectorV2


BLIND_SEED = 946273
REPORT = OUTPUT.with_name("event_salience_v2.json")

# Only this audit sees these test expressions. This is one controlled rewrite
# per phrase, not a random sample of natural Chinese or an independent teacher.
BLIND = {
    "如果我要取回": "现在想把那件",
    "，按最后确认的记录得去哪儿找？": "拿回来，按最后一次核实该上哪儿去？",
    "保管这件东西的人是谁？": "这东西一直是由哪位代管的？",
    "那人最先带着它去了什么地方？": "他带上它以后，第一个到达的地点是哪？",
    "层层转述中，最后被描述为持有那个想法的人是谁？只给人名。": "转了好几道，话里究竟谁才有那个想法？报名字即可。",
    "只说那个人原本相信": "且不考虑查证，此人先前相信",
    "在哪，别混入查证的结果。": "会在哪个地方？",
    "那实际核实的地点呢？": "后来查实的具体地点是哪里？",
    "最先把东西借出去的人是谁？": "东西起初是从谁手里借出去的？",
    "真正借到它、又把它还回去的人是谁？": "有谁既把它借到手，也还给了原主？",
    "最后提到的那次，到底是谁提出请求却没借成？": "再说最后那个开了口却没借成的，指哪位？",
    "假如雨天计划按原样执行，": "假设照原先下雨时的安排，",
    "应该送到哪里？": "该送往什么地方？",
    "放下假设，实际送到了哪？": "撇开假想，这东西实际运去了哪儿？",
    "天气改变之前最初寄放处在哪？": "还没变天时，这东西最初搁在哪儿保管？",
    "第一次真的挪动之后停在哪里？": "首次被真正挪过以后放哪儿了？",
    "只按已经发生的变动，最后在哪儿？": "从已经落实的变动看，末了放在何处？",
    "既然有人写错了，那条被作废的记录写的是哪个地点？": "写错而取消的那一笔，当时填的是哪处地方？",
    "收好后，我把": "收拾停当，我将", "放进了": "放入了", "我后来把": "我过后将",
    "装进": "放进", "现在就收在": "如今就放在", "我顺手将": "我随手把",
    "后来收进": "随后放进", "塞到了": "塞在了", "负责保管": "帮忙管着",
    "我把": "我这边把", "交给了": "交托给", "带着这些东西先到了": "拿上这些东西头一站就到了",
    "带着": "携着", "出发了": "启程了", "先由": "先交给",
    "最后核对，": "末了查实，", "连同手上的行李都到了": "带着手头的行李抵达了",
    "向我透露": "同我提过", "在便条上写道": "在留言里写下", "在信里讲": "来信提到",
    "转述道": "把原话转给我说", "一直以为": "此前始终以为",
    "管理员亲自核查后更正，实物": "管理人员本人查验后纠正了说法，",
    "现放在": "实际摆在", "一开始，": "最开始时，", "归还了": "归还的是",
    "由原主人亲手签收": "由物品原主亲自签字收回",
    "并非没有问过": "不是未曾问过", "只是始终没借到": "无奈始终没借成",
    "本来寄放在": "原是寄存在", "如果明天下雨": "倘若明天遇到雨天",
    "就会把": "便会将", "这只是预案": "这仅仅是事先的打算",
    "后来天气晴朗": "后来天公作美，没有下雨", "并未执行雨天的计划": "就没走下雨那套方案",
    "其实把": "实际是将", "送到了": "送抵了",
    "我记得": "照我的印象，", "第一次更新": "第一回改了地方",
    "从原处搬到了": "离开原先的位置，搬往", "第二次确实搬动了": "第二次也确实挪过",
    "改放到": "后来换放在", "随后确认笔误，划掉了这一条": "后来确定写岔了，这笔记录被勾销",
    "看到了": "瞧见了", "布置下周的展览": "为下星期的展览做准备",
    "能不能用": "能否把", "当礼物": "当成礼品", "大家商量下个周末去": "大伙儿打算下个周末上",
    "没有动": "还在原地", "是朋友的": "归朋友所有", "若有空": "假如抽得开身",
    "来了新朋友": "有新伙伴来访", "打算带上": "想带着", "没说过要把": "从没提过把",
    "那边借走的": "那头借出来的", "已经还回来了": "早已还了回去",
    "那组只整理了": "所在的小组仅收拾了", "开放时间提前了": "比原来早开门",
    "同一天下午": "仍是那天下午", "有人误以为": "有人错误地以为", "刚从": "才从",
}
RULE = re.compile("|".join(map(re.escape, sorted(BLIND, key=len, reverse=True))))


def reword(s):
    return RULE.sub(lambda m: BLIND[m.group()], s)


def changed(part):
    def apply(lines, queries):
        edited = [reword(s) for s in lines] if part != "questions" else lines
        questions = [reword(q) for q in queries] if part != "events" else queries
        if part != "events" and any(a == b for a, b in zip(queries, questions, strict=True)):
            raise ValueError("unmodified question in held-out panel")
        return edited, questions
    return apply


def run(count=150):
    if count < 25 or count % 25:
        raise ValueError("use complete cycles of 25 scenes")
    torch.set_num_threads(2)
    models = {"v1": EventSelector.load(), "v2": EventSelectorV2.load()}
    paths = {"v1": CHECKPOINT, "v2": CHECKPOINT_V2}
    hashes = {k: sha256(p.read_bytes()).hexdigest() for k, p in paths.items()}
    result = dict(
        checkpoint_sha256=hashes, memory_cap=MEMORY, output_cap=BUDGET,
        thresholds={name: model.threshold for name, model in models.items()},
        units="Same scenes for both readers. Current question source sets. Character totals are per turn. No generation.",
    )
    for part in ("fresh", "questions", "events", "both", "interleaved"):
        mode = "interleaved" if part == "interleaved" else "fresh"
        transform = None if part == "fresh" else changed(part)
        result[part] = {}
        for name, model in models.items():
            report = audit(model, mode, count, BLIND_SEED, transform=transform)
            # Keep the full per-family breakdown only for the two strongest shifts.
            if part not in ("both", "interleaved"):
                del report["learned_groups"]
            result[part][name] = report
            c = report["arms"]["learned"]
            print(part, name, {k: c[k] for k in ("hits", "turns", "exact", "missed", "distractors")}, flush=True)
    if hashes != {k: sha256(p.read_bytes()).hexdigest() for k, p in paths.items()}:
        raise RuntimeError("checkpoint changed while scoring")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=150)
    torch.set_num_interop_threads(1)
    run(**vars(parser.parse_args()))
