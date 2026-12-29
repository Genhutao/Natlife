"""Restore an omitted first-person subject in compact self-affect reports.

The installed affect model occasionally treats “我被老板骂了，很难过” as
somebody else's sadness while the same sentence with an explicit second “我”
is read as the speaker's feeling. This narrow normalization preserves meaning
and refuses third-party noun phrases, quotes, and already-subjects clauses.
"""
from __future__ import annotations

import re

EMOTION = (
    r"(?:难过|伤心|委屈|生气|愤怒|害怕|担心|焦虑|紧张|孤独|失落|沮丧|崩溃|疲惫|"
    r"开心|高兴|快乐|激动|松了口气|暖心)"
)
MODIFIER = r"(?:真的|实在|有点|有些|稍微|特别|非常|十分|极其|比较|很|太|挺|好)"
CLAUSE = re.compile(
    rf"^(?P<prefix>我(?!的?(?:朋友|同事|同学|老板|老师|家人|爸爸|妈妈|父亲|母亲|哥哥|姐姐|弟弟|妹妹|孩子|室友|对象|伴侣|猫|狗|宠物))"
    rf"[^，,。；;！!？?]{{1,24}})[，,](?P<emotion>{MODIFIER}*{EMOTION})(?P<tail>[。.!！~～\s]*)$"
)
FORBIDDEN = re.compile(r"他|她|它|他们|她们|据说|听说|他说|她说|引号|故事|台词|如果|要是|假如")


def normalize_self_report(text):
    if not isinstance(text, str):
        return text
    clean = text.strip()
    found = CLAUSE.fullmatch(clean)
    if found is None or FORBIDDEN.search(clean):
        return text
    emotion = found["emotion"]
    if emotion.startswith("我"):
        return text
    return f"{found['prefix']}，我{emotion}{found['tail']}"
