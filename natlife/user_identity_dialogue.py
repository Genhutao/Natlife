"""Disambiguate epistemic questions about the user's identity from model identity."""
from __future__ import annotations

from dataclasses import dataclass
import re

PREFIX = r"^(?:(?:我的意思是|我是说|就是说|我的意思就是|我想问的是)[，,:：]?\s*)?"
ASK = re.compile(
    PREFIX
    + r"(?:你)?(?:认为|觉得|以为|猜)(?:一下)?"
    r"(?:我(?:到底)?是谁|在?跟你?(?:聊天|说话)的(?:这个人|人)(?:也就是我)?(?:到底)?是谁|"
    r"跟你?(?:聊天|说话)的这个我(?:到底)?是谁)"
    r"(?:呢|吗|呀|啊|嘛)?[？?。！!]*$"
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
    clean = text.strip()
    if ASK.fullmatch(clean) is None:
        return None
    options = (
        "你是在问我怎么判断你的身份。你说的是你，不是我。你还没有告诉我可核实的称呼，所以我不能说你是谁。",
        "这句话问的是「你认为我是谁」，主语是你。我目前没有确认你身份的可靠信息，不能替你编一个名字或角色。",
        "我明白你在问：在跟我聊天的这个人是谁。我的答案是还不知道；如果之前说过名字，你可以提醒我。",
        "你想知道我怎样看待你的身份。没有明确线索时我只能保留不确定，不会把「我」误听成「你」或反过来。",
    )
    return Reading(
        options[int(variant) % len(options)], (int(turn),),
        dict(event="epistemic_identity", action="clarify", referent="user",
             addressed_to="user", speaker="user", answered=False, written=False,
             confidence=0.97), None,
    )
