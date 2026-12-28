"""User-requested acting manner for an explicit hostile or scolding role."""

from dataclasses import dataclass
import re

CAST = re.compile(r"扮演|扮成|假装|演|当成")
SELF_ROLE = re.compile(r"(?:我(?:自己)?(?:想|要|来)|让我自己|我来)(?:扮演|扮成|演|当)")
TRAIT = re.compile(r"脾气(?:很坏|坏|暴躁|差)|坏脾气|毒舌|刻薄|暴躁|凶巴巴|很凶|凶一点|坏一点")
SCOLD = re.compile(r"骂我|骂两|训我|凶我|呵斥|损我")
ROLE = (
    ("cat", re.compile(r"小猫|猫咪|猫")),
    ("villain", re.compile(r"反派|魔王|坏蛋|恶人|恶棍|大魔王")),
    ("knight", re.compile(r"骑士")),
)


@dataclass(frozen=True)
class Directive:
    role: str
    trait: str
    scold: bool


def parse(text):
    text = text if isinstance(text, str) else ""
    if SELF_ROLE.search(text) or not CAST.search(text):
        return None
    trait = TRAIT.search(text)
    scold = SCOLD.search(text)
    if trait is None and scold is None:
        return None
    role = next((name for name, pattern in ROLE if pattern.search(text)), "cast")
    return Directive(role, trait[0] if trait else "毒舌", bool(scold))


def speak(directive, variant=0):
    lines = {
        "cat": (
            "（压低耳朵，喵呜一声）少来惹我。再凑近一步，我就挠你。",
            "喵！你烦不烦？别把我当温顺的小猫，我可没那么好的脾气。",
            "哼，先把手拿开。再敢命令我，我就真哈你。",
            "喵呜——你最好识相点。今天这只猫，不打算对你客气。",
        ),
        "villain": (
            "哼，你倒真敢开口。想听我骂你？先把你那点胆子收好。",
            "我脾气可不好，你最好别得寸进尺。再催一句，我就翻脸。",
            "站直了再跟我说话。你以为自己有什么资格命令我？",
            "呵，口气不小。你要是真想惹我，就别怪我把话说得难听。",
        ),
        "knight": (
            "站住。再敢用这种口气跟我说话，就别怪我当场翻脸。",
            "我的脾气可不算好。把你的轻慢收起来，否则自己承担后果。",
            "退后一步。你以为骑士就必须任你差遣？",
            "够了。你若继续挑衅，我可不会再给你留情面。",
        ),
        "cast": (
            "好，我按你说的坏脾气来。别指望我客气，你再碰我一下试试。",
            "你要求我凶一点？行。少拿命令的口气跟我说话。",
            "哼，我可没打算顺着你。再惹我，我就不客气了。",
            "你最好收敛一点。我现在扮演的，可不是个会好声好气的人。",
        ),
    }
    return lines[directive.role][variant % 4]
