"""Distill minimal-pair requests for a citation versus a new conversation topic."""

import json
import random
import re

from .prose import read_json
from .studio import OBJECTS, SCENES, SPEAKERS, STYLES, Task

CONTRASTS = "询问自然现象的原因 改问另一个物品 单纯重复问地点 想知道你为什么喜欢某物 让对方停止解释 否认原先的依据 询问具体怎么去一个地方 聊天中的调侃 询问证据这个词的意思 询问学习方法 改聊一个人的爱好 询问一句无关的话是什么意思 改问人的年龄 指出地点已经变了 请对方讲个故事 扮演小动物".split()
TARGETS = "问证据出处 问推断理由 想串联所有线索 怀疑说法的可信度 想知道是之前哪句话提供了信息 询问来龙去脉 请解释刚给的结论 追问怎么知道这个位置的".split()


def form_task(serial, seed):
    r = random.Random(seed * 38694 + serial)
    thing = r.choice(OBJECTS)
    scene = r.choice(SCENES)
    name = r.choice(SPEAKERS)
    mode = r.choice(STYLES)
    target = TARGETS[serial % len(TARGETS)]
    neg = CONTRASTS[(serial // len(TARGETS)) % len(CONTRASTS)]
    intro = f"用户先说明{name}替他拿着{thing}，又提到{name}在{scene}。助手刚回答可以去{scene}找{thing}。请写自然的用户追问，风格{mode}。"
    prompt = f"""{intro}
只返回一个 JSON 对象，正好两个键。ask 数组写 4 条用不同说法追索上一答依据的短句，重点{target}。switch 数组写 4 条不需要解释上一答的短句，主题是{neg}。正反两组尽可能有相同词汇，意图不同。每条是独立的一个追问，不要引用别人发言。可以省略已知信息、夹口头语、倒装、有偶然的错别字。写些 2 到 6 个字的，也写些 10 到 30 个字的。"""
    return Task(
        serial,
        "clause2",
        target,
        neg,
        seed,
        (
            {"role": "system", "content": "编写原创中文多轮对话的最小对比训练样本。不要写解释。"},
            {"role": "user", "content": prompt},
        ),
        760,
    )


def parse_pairs(text, *, compact=False):
    obj = read_json(text)
    if not isinstance(obj, dict) or set(obj) != {"ask", "switch"}:
        raise ValueError("format")
    seen = set()
    for seq in obj.values():
        if not isinstance(seq, list) or not ((len(seq) == 4) if compact else (5 <= len(seq) <= 12)):
            raise ValueError("count")
        for s in seq:
            if not isinstance(s, str) or not 2 <= len(s.strip()) <= 60 or re.search(r"[\n<>]", s):
                raise ValueError("content")
            k = re.sub(r"[。，！？.,!?\s]", "", s)
            if not k or k in seen:
                raise ValueError("duplicate")
            seen.add(k)
    return obj


def labeled(db):
    rows = db.execute(
        "select serial,payload from accepted where version in ('clause1','clause2') order by serial,uid"
    )
    used = {}
    conflict = set()
    for serial, payload in rows:
        for cls, items in json.loads(payload).items():
            for s in items:
                k = re.sub(r"[。，！？.,!?\s]", "", s)
                lbl = int(cls == "ask")
                if k in used and used[k][1] != lbl:
                    conflict.add(k)
                used.setdefault(k, (s, lbl, serial))
    for key, row in used.items():
        if key not in conflict:
            yield row
