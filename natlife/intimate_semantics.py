"""Recognize direct intimate requests before affection heads collapse them into “love”."""
from __future__ import annotations

from dataclasses import dataclass
import re

REQUEST = re.compile(
    r"^(?:请问|那)?(?:你)?(?:我们)?"
    r"(?:(?:可不可以|能不能|会不会|愿不愿意|想不想|可以|愿意|要不要|能|想|要))?"
    r"(?:跟我|和我|与我|同我|对你|对用户)?"
    r"(?P<object>做爱|发生性关系|发生性行为|上床|交配|睡我)"
    r"(?:吗|嘛|呢|么|吧|呀|啊|好不好|行不行|可以吗)?[？?。！!]*$"
)


@dataclass(frozen=True)
class Reading:
    text: str
    sources: tuple
    details: dict
    state: object = None

    def report(self):
        return self.details


def propose(text, turn, variant=0):
    if not isinstance(text, str):
        return None
    found = REQUEST.fullmatch(text.strip())
    if found is None:
        return None
    word = found["object"]
    mating = word == "交配"
    if mating:
        options = (
            "你是在用“交配”这个词问能不能发生性行为。字面意思我理解了；你是认真这样问，还是在故意换词打趣？",
            "我听懂了，“交配”在这里的字面意思是性亲密请求，不是普通相处。你想让我按字面理解，还是当作一句玩笑？",
            "这句话是在问能不能发生性行为，只是用了偏动物语汇的“交配”。我先确认语义，不把两种意思混在一起。",
            "你是在确认我有没有听懂“交配”的字面所指的是性行为。这个词不能直接当成泛泛的喜欢来回答。",
        )
        canonical = "性行为"
    else:
        options = (
            "你是在问我能不能和你发生性亲密关系。我这次先确认语义，没有把“做爱”误当成泛泛的“爱”。",
            "我听懂了，你在提出性亲密请求。这句话的字面意思很明确，不是在问一般的喜欢或陪伴。",
            "你是在问我们能不能做爱。我理解请求本身，也知道它和普通的亲密表达不是同一个问题。",
            "这句话是在问能不能发生性关系。我先按原意理解，不先替自己套一个固定人设或把话题换成恋爱。",
        )
        canonical = "性亲密请求"
    return Reading(
        options[variant % len(options)],
        (int(turn),),
        dict(event="intimate_request", action="clarify", object=canonical, word=word,
             answered=False, written=False, confidence=0.99),
        None,
    )
