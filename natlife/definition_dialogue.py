"""Recognize definition questions before a conversational-topic head can misroute them."""
from __future__ import annotations

from dataclasses import dataclass
import re

LEADING = re.compile(
    r"^(?:请问|你知道|你明白|你觉得)?(?:什么是|什么叫|何为)(?P<topic>[^，。！？?!]{1,20}?)[吗呢呀？?。]*$"
)
TRAILING = re.compile(
    r"^(?:请问|你知道|你明白|你觉得|请解释一下|解释一下|说说)?"
    r"(?P<topic>[^，。！？?!]{1,20}?)(?:到底是什么|是什么意思|是什么东西|的含义是什么|怎么解释|是什么|是啥)"
    r"[吗呢呀？?。]*$"
)
BANNED = re.compile(r"如果|假如|据说|听说|转述|翻译|举例|这句话|\?|？")
RELATIONAL = re.compile(
    r"^(?:请问|你知道|你明白|你觉得)?(?:我|你|他|她)(?:自己|们)?(?:的)?"
    r"(?:喜欢|爱|讨厌|记得|说了|想|叫|最.{1,10}的?|是什么|是谁|在哪|怎么样)"
)
FOLLOW = re.compile(
    r"^(?:那|那你|现在|请)?(?:尝试|试着)?(?:用)?(?:一句话|简短地?|简单地?|通俗地?)?(?:来)?"
    r"(?:说明|解释|概括|描述|讲|说)(?:一下|明白|清楚)?(?:呢|吗|呀)?[？?。]*$"
)


@dataclass(frozen=True)
class Pending:
    topic: str
    turn: int


def expired(state, turn):
    return state is not None and not 0 <= turn - state.turn <= 3


@dataclass(frozen=True)
class Reading:
    text: str
    sources: tuple
    details: dict
    state: object = None

    def report(self):
        return self.details


def target(text):
    if not isinstance(text, str):
        return None
    clean = text.strip()
    for pattern in (LEADING, TRAILING):
        found = pattern.fullmatch(clean)
        if found and not BANNED.search(found["topic"]) and not RELATIONAL.fullmatch(clean):
            return found["topic"]
    return None


def propose(text, variant=0, turn=0):
    topic = target(text)
    if topic is None:
        return None
    options = (
        f"你是在问「{topic}」这个概念是什么。我暂时没有学到它可靠的定义，不会把这个问题误当成你的爱好。",
        f"我明白你想知道「{topic}」是什么，但我目前没有足够可靠的定义，先不乱猜。",
        f"关于「{topic}」是什么，我还缺可靠知识。你问的是概念本身，不是你或我的喜好。",
        f"我知道你在问「{topic}」的含义；这个概念的定义我现在还没有把握，不能装作知道。",
    )
    return Reading(
        options[variant % len(options)],
        (),
        dict(event="definition", action="unknown", object=topic, confidence=0.98, answered=False),
        Pending(topic, int(turn)),
    )


def follow(state, text, turn, variant=0):
    clean = (text or "").strip()
    if state is None or expired(state, int(turn)) or not FOLLOW.fullmatch(clean):
        return None
    options = (
        f"可以。你想让我把「{state.topic}」压成一句话。我还是缺少它的可靠定义，不能假装能准确概括。",
        f"我明白这是一句话概括「{state.topic}」的追问。关于这个对象，我仍只能坦白说不知道，或者听你给一个例子再归纳。",
        f"你说的还是「{state.topic}」的定义。短说也只能是：我目前没有把握，不会用猜想来代替理解。",
        f"这一步要先压缩「{state.topic}」的概念。我仍缺可靠知识，可以反问你想从哪个使用场景说明。",
    )
    return Reading(
        options[variant % len(options)],
        (state.turn,),
        dict(event="definition_follow", action="summarize", object=state.topic,
             confidence=0.96, answered=False),
        None,
    )
