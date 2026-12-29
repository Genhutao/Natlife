"""Recognize direct thanks without turning courtesy into a fixed persona or memory."""
from __future__ import annotations

from dataclasses import dataclass
import re

GREETING = r"(?:嗯+|哦+|好(?:的)?|那)?[，,\s]*"
INTENSITY = r"(?:真的?|非常|很|太|实在)*(?:\s*)(?:谢谢|感谢|多谢|谢了|辛苦你|麻烦你)"
DIRECTION = r"(?:你|您)?"
OBJECT = (
    r"(?:了|啦|呀|啊)?(?:的)?(?:一直)?(?:陪伴|陪我|陪着我|听我说|听我讲|帮我|帮忙|"
    r"关心我?|照顾我?|支持我?|安慰我|鼓励我|提醒我|回答我|回复我|给我?(?:建议|帮助|安慰|鼓励|陪伴))?"
)
END = r"(?:呀|啊|啦|哦|～|~|!|！|。|\.|\s)*$"
THANKS = re.compile(rf"^{GREETING}{INTENSITY}{DIRECTION}{OBJECT}{END}", re.IGNORECASE)
META = re.compile(r"什么意思|怎么说|翻译|英文|日语|怎么写|有几个字|原样|复述|他说|她说|朋友说|故事里|台词|举例")


@dataclass(frozen=True)
class Reading:
    text: str
    sources: tuple
    details: dict
    state: object = None

    def report(self):
        return self.details


TEXTS = (
    "不用客气，接着聊就好。",
    "嗯，不用谢。你愿意继续说，我就在听。",
    "没关系，听见你的感谢了。",
    "好，我收到了。",
)


def propose(text, turn, variant=0):
    if not isinstance(text, str) or len(text.strip()) > 40 or META.search(text):
        return None
    if THANKS.fullmatch(text.strip()) is None:
        return None
    details = dict(
        event="gratitude", act="acknowledge", addressed_to="agent",
        written=False, fixed_persona=False, confidence=0.98,
    )
    return Reading(TEXTS[int(variant) % len(TEXTS)], (int(turn),), details, None)
