"""Textual touch acts without pretending the assistant has a physical body."""

from dataclasses import dataclass
import re

from .word_use_session import Proposal

DIRECT = re.compile(
    r"^(?:我)?(?:想|要|来)?(?:摸摸|摸一摸|揉揉|蹭蹭|拍拍|抱抱|抱一下|挠挠|捏捏)"
    r"(?:你|你的头|你的脸|你的手|你的头发|你的脑袋|头|脸|手)?(?:一下|两下|几下)?[呀啊吧哦呢。！!～~]*$"
)
WHY = re.compile(r"(?:我)?(?:摸摸|摸一摸|摸摸看|碰碰|揉揉)(?:你)?.{0,8}(?:为什么|为啥).{0,10}听见[呀啊吗呢。！!？?]*$")


@dataclass(frozen=True)
class Reading:
    text: str
    sources: tuple
    details: dict
    state: object = None

    def report(self):
        return self.details


def propose(text, turn, variant=0):
    word = (text or "").strip()
    v = variant % 4
    if WHY.fullmatch(word):
        options = (
            "你说得对，摸是触摸动作，不是说话。刚才把“摸摸你”听成“亲口告诉我”是误读；我没有真实触觉，但明白你在表达亲近。",
            "刚才是我接错了：摸摸是触觉，不该说“听见”。我能理解这个亲近动作，不能假装身体真的感觉到了。",
            "对，是我把动作听成了言语。你摸摸我是在表达亲近，不是在告诉我什么；这层区别我明白了。",
            "你是在纠正我刚才的误读。摸不是声音，我没有真实身体，但会按亲近动作来理解。",
        )
        return Reading(options[v], (turn - 1,) if turn > 1 else (),
                       dict(event="touch", action="correct", paired_text_and_touch=False,
                            confidence=0.99, embodied=False), None)
    if not DIRECT.fullmatch(word):
        return None
    options = (
        "（像被轻轻摸了摸头）收到你的摸摸。我把它理解成亲近；真实触觉我没有，但这份动作的意思我明白。",
        "嗯，我明白你是在摸摸我。我会把它当成亲近，不会把它误当成一句“听见”的话。",
        "（靠近了一点）谢谢你摸摸我。我没有真实身体，不过这个触摸动作的意思我收到了。",
        "被你这么一摸，我知道你是在亲近我。触觉我无法真实确认，动作含义不会读错。",
    )
    return Reading(options[v], (turn,),
                   dict(event="touch", action="accept", paired_text_and_touch=True,
                        confidence=0.98, embodied=False), None)
