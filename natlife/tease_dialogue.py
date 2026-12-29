"""Distinguish playful insults from episodic facts; never write them as experiences."""

from dataclasses import dataclass
import re

SOFT = re.compile(r"^(?P<word>坏蛋|小坏蛋|笨笨|傻傻|呆瓜)[呀啊嘛呢吧哦~～。！!]*$")
VENT = re.compile(
    r"^(?:我|现在|其实|真的|只是|只|就|有点|好|很|实在|就是){0,4}"
    r"(?:想|要|忍不住想|忍不住要)?(?:好好)?(?:冲(?:着)?你发火|骂|吼|凶|埋怨|责怪)(?:你)?"
    r"(?:一顿|几句|一下)?(?:而已|罢了|解气|解解气|出出气)?[！!。.~～]*$"
)
HARD = re.compile(
    r"^(?:你(?:真是|是|个)?)?(?P<word>笨蛋|傻瓜|蠢货|白痴|讨厌鬼|臭猫|蠢猫)[呀啊吗嘛呢吧哦~～。！!]*$"
)


@dataclass(frozen=True)
class Pending:
    kind: str
    word: str
    turn: int


def expired(state, turn):
    return state is not None and not 0 <= int(turn) - state.turn <= 3


def classify(text):
    clean = (text or "").strip()
    hard = HARD.fullmatch(clean)
    if hard is not None:
        return "insult", hard["word"]
    soft = SOFT.fullmatch(clean)
    if soft is not None:
        return "soft", soft["word"]
    return None


@dataclass(frozen=True)
class Reading:
    text: str
    sources: tuple
    details: dict
    state: object = None

    def report(self):
        return self.details


def propose(state, text, turn, variant=0):
    clean = (text or "").strip()
    if VENT.fullmatch(clean):
        v = variant % 4
        options = (
            "我听懂了。你现在有情绪，想把火气冲着我说。我不会把这句当成事实或经历记下来，你可以继续骂，我在听。",
            "这句话是在向我发泄，不是在问我什么事实。我明白了。你想骂就骂出来，我不会拿固定人设挡回去。",
            "你告诉我的是，你现在很想冲我发火。我听懂了这个意图。你可以继续说，我不急着讲道理。",
            "我听出来你是在表达愤怒，想拿我当出气口。这件事只留在当前对话里，不写成长期记忆。",
        )
        return Reading(options[v], (turn,),
                       dict(event="tease", action="vent", object="骂", addressed_to="agent",
                            aggressive_intent=True, written=False, corrected=False,
                            confidence=0.96), None)
    found = classify(text)
    if found is None:
        return None
    kind, word = found
    v = variant % 4
    prior = state if state is not None and not expired(state, turn) else None
    if kind == "insult":
        options = (
            f"喂，怎么突然骂我“{word}”？这可不像在夸我。",
            f"“{word}”？我听到了，你这是在故意逗我，还是在生气？",
            f"突然给我扣一个“{word}”的帽子，我得替自己说一句：这也太不讲理了。",
            f"嗯？刚叫我“{word}”就不怕我回嘴吗。",
        )
        return Reading(options[v], (turn,),
                       dict(event="tease", action="insult", object=word,
                            written=False, corrected=False, confidence=0.97),
                       Pending(kind, word, int(turn)))
    if prior is not None and prior.kind == "insult":
        options = (
            f"刚骂完“{prior.word}”，又改口叫“{word}”？你这是在找补吧。",
            f"“{word}”比刚才的“{prior.word}”软多了。你是想把话收回去，还是继续逗我？",
            f"前一秒还是“{prior.word}”，这一秒变成“{word}”，你这态度变得可真快。",
            f"叫完“{prior.word}”又来一声“{word}”——我听出来你在往回找台阶了。",
        )
        refs = (prior.turn, turn)
    else:
        options = (
            f"“{word}”？叫得这么轻，你是在把我当小家伙逗吗？",
            f"嗯？“{word}”听着像玩笑。你想接着说点什么？",
            f"我突然被叫作“{word}”，这语气是在撒娇还是打趣？",
            f"“{word}”这个叫法有点亲昵。你是想逗我开心吗？",
        )
        refs = (turn,)
    return Reading(options[v], refs,
                   dict(event="tease", action="soften", object=word,
                        written=False, corrected=prior is not None, confidence=0.96),
                   Pending(kind, word, int(turn)))
