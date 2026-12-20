"""Curriculum for following dated evidence across event types and incomplete turns."""

from dataclasses import dataclass

from .timeline_data import SLOTS
from .timeline_variation import GIVEN, NAMES, value_for, variation
from .turn_perception import contextual


@dataclass
class Link:
    text: str
    kind: int
    target: int = -100
    key: int = -100
    item: str = ""
    cue: str = ""


TOPIC = (
    ("早晨吃了什么", "早上点了啥", "早餐吃的是啥", "早饭是什么", "早饭我吃了什么"),
    ("午饭吃的什么", "午餐是什么", "中午我吃了啥", "午饭吃的啥", "中午吃了什么", "中午点了啥"),
    ("晚餐选的什么", "晚饭点的什么", "晚上吃了啥", "晚上吃了什么", "晚饭是什么", "我晚上吃的啥"),
    ("出门坐的什么", "我是怎么去的", "回家坐了什么车", "靠什么出行", "出行方式是什么", "坐什么去的"),
    ("去了哪里", "去过哪儿", "去了哪", "我去了什么地方", "去的是哪儿", "到过哪里"),
    ("在做什么", "都干了什么", "忙了些什么", "做的什么事", "我在忙什么", "有什么活动"),
    ("心情如何", "是什么心情", "情绪怎么样", "我感觉怎么样", "心情怎么样", "心情好不好"),
    ("看的什么书", "读了哪本书", "读了啥", "看了哪本书", "在读什么书", "读的是什么"),
)
INTRO = (
    "你还记得",
    "帮我想一想，",
    "我有点想不起来，",
    "问个事，",
    "那你知道",
    "还记不记得",
    "想问问",
    "再回忆一下，",
    "我想知道",
    "请问",
    "",
    "",
    "",
    "",
)
WHEN = (
    "的那一天",
    "那天",
    "的那天",
    "那次",
    "的那次",
    "那一回",
    "的时候",
    "的那回",
    "的当天",
    "那一天",
    "那回",
)
SUBJECT = ("", "我", "咱们", "我们", "我", "")
MARKER = (
    "再给个线索，",
    "给你点提示，",
    "当时",
    "想起来了，",
    "那天是",
    "我记得",
    "我想起来了，",
    "提示一下，",
    "那一次",
    "那天",
    "线索是",
    "给你个提示，",
    "我再补充一下，",
    "我说的是",
)
PEER = ("跟", "和", "与", "同", "陪")
TOGETHER = ("一块儿", "一块", "一起", "一道", "一起", "一同", "")
SINGLE = (
    ("坐{v}", "乘{v}", "坐上{v}", "搭{v}", "搭乘{v}", "乘坐{v}", "坐{v}出门"),
    ("去{v}", "去了{v}", "在{v}", "去逛{v}", "逛{v}", "去过{v}", "到{v}", "到了{v}", "去了一趟{v}"),
    ("忙着{v}", "在{v}", "正在{v}", "练习{v}", "一直在{v}", "忙着做{v}"),
    ("有点{v}", "感觉{v}", "特别{v}", "感到{v}", "心情{v}", "很{v}", "觉得{v}"),
    (
        "读《{v}》",
        "看《{v}》",
        "看完《{v}》",
        "读完《{v}》",
        "在看《{v}》",
        "在读《{v}》",
        "读了《{v}》",
    ),
)


def example(rng):
    p = rng.random()
    if p < 0.43:
        if rng.random() < 0.4:
            q = variation(rng).text
        else:
            q = contextual(rng)[0]
        return Link(q, 0)
    end = rng.choice(("", "。", "？", "呀", "呢？", "吗", "啊", "呢", "?", "？", "。", "呢。", ""))
    person = rng.choice(NAMES) + "".join(rng.choices(GIVEN, k=rng.randint(1, 3)))
    with_peer = rng.choice(PEER) + person + rng.choice(TOGETHER)
    if p < 0.62:
        text = rng.choice(
            (
                rng.choice(MARKER)
                + rng.choice(SUBJECT)
                + with_peer
                + rng.choice(("的", "来着", "去的", "呢", "的呀", "吃的", "吃饭", "在一块", "")),
                rng.choice(MARKER) + "同行的人是" + person,
                rng.choice(MARKER) + "还有" + person,
                rng.choice(MARKER) + "旁边坐的是" + person,
                "想起来没有？那次是和" + person + "一起的",
                "那顿饭是我跟" + person + "一块吃的",
                "给点线索吧，是" + person + "跟我一起",
                "试试这个线索，那次和" + person + "一块儿",
            )
        )
        return Link(text + end, 2, cue=person)
    key = rng.randrange(8)
    value = value_for(rng, max(0, key - 2))
    target = rng.choice([f for f in range(8) if f != key])
    if key < 3:
        clue = (
            rng.choice(SLOTS[key])
            + rng.choice(("吃", "吃了", "点", "点了", "吃到", "吃过", "吃的是"))
            + value
        )
    else:
        clue = rng.choice(SINGLE[key - 3]).format(v=value)
    if rng.random() < 0.57:
        person = with_peer = ""
    actor = rng.choice(SUBJECT)
    anchor = actor + with_peer + clue
    if key in (3, 4, 5) and with_peer and rng.random() < 0.26:
        anchor = actor + clue + rng.choice(("时", "，")) + "和" + person + "在一起"
    query = rng.choice(TOPIC[target])
    if p < 0.7:
        return Link(
            rng.choice(MARKER)
            + anchor
            + rng.choice(("", "来着", "呢", "，记起来了吗", "，再想想", "的那天"))
            + end,
            3,
            key=key,
            item=value,
            cue=person,
        )
    when = rng.choice(WHEN)
    text = rng.choice(
        (
            anchor + when + rng.choice(("", "，", "，我", "，那时", "我")) + query,
            anchor + when + "还记得" + query,
            query + "来着？我说的是" + anchor + when,
            query + "？就是" + anchor + when,
            query + "？" + anchor + when,
            "还记得" + anchor + when + "吗？" + query,
            anchor + when + "，" + query,
        )
    )
    return Link(rng.choice(INTRO) + text + end, 1, target, key, value, person)
