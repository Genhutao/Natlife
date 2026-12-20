"""Additional contrasts for self-report, direct clarification and expressive role beats."""

from .bond_practice import BIDS, DIRECT, SYSTEM
from .companion_practice import CAPABILITIES
from .companion_practice import rows as companion
from .curriculum import example, write
from .performance_practice import VOICES, setting
from .performance_practice import rows as acting


def cues():
    for voice, lines in VOICES.items():
        for q in ["！", "!!", "！!", "哇", "呀！", "诶！", "啊！", "哇哦！"]:
            yield example(q, lines[2], "startle", setting(voice))
        for q in [
            "别跳出角色",
            "怎么就回来了",
            "我没让你回来啊",
            "不是让你退场",
            "不要退出角色",
            "继续演啊",
            "别停呀",
        ]:
            yield example(q, lines[4], "stay", setting(voice))
        for q in ["？", "？？", "???", "哪句话？"]:
            yield example(q, lines[7], "ask", setting(voice))
        for q in ["我喜欢你喵", "喜欢我嘛", "你爱不爱我啊", "你喜欢我么", "喜不喜欢我呀"]:
            yield example(q, lines[0], "affection", setting(voice))
    for i, row in enumerate(acting()):
        if i % 2 == 0:
            yield row


def ability():
    for i, questions in [
        (6, "你能做我的朋友吗|你能不能和我做朋友|你可以和我当朋友吗|我能当你的朋友么"),
        (
            7,
            "你自己有情感吗|你有没有情绪啊|你真的感受得到快乐吗|你也会难过吗|你能体验感情吗|你会有真实情感吗|你有感受吗|你是不是也会有感情|你有自己的情绪吗|你会有真正的感情吗",
        ),
        (
            8,
            "你自己有意识吗|你自我意识产生了吗|你确定自己存在吗|你有意识了没有|你有自我么|你真的知道自己是谁吗",
        ),
        (0, "所以你到底爱不爱我|你爱我么|你会对我产生爱情吗|会爱我吗"),
        (1, "喜欢我嘛|喜欢我么|真心喜欢我吗|你会喜欢我嘛"),
        (3, "会想我吗|你会想起我吗|想我了没|想我么"),
        (4, "你会讨厌我吗|你觉得我很烦吗|你会不会烦我|嫌弃我吗"),
    ]:
        for q in questions.split("|"):
            for j, suffix in enumerate(("", DIRECT)):
                yield example(q, BIDS[i][j + 1], "affect", SYSTEM + suffix)
    for q in [
        "你真的能听懂我说的话吗",
        "能理解我讲的话吗",
        "你能够理解我的意思吗",
        "听得明白我说的是什么吗",
        "你听得懂我说的话么",
        "你可以读懂我的话吗",
        "你理解我的话吗",
        "能听懂我的话吗",
        "你可以理解我说的话么",
        "你能不能理解我的话呀",
        "你能理解我的话么",
        "可以理解我的话嘛",
        "你完全理解我说的话吗",
    ]:
        for suffix, answer in zip(
            ("", DIRECT),
            (CAPABILITIES[0][-2], "能理解你用文字表达的意思，但我有时也会误解。"),
            strict=True,
        ):
            yield example(q, answer, "language", SYSTEM + suffix)
    for i, row in enumerate(companion()):
        if i % 3 == 0:
            yield row


if __name__ == "__main__":
    write("beat_refine.jsonl", cues())
    write("companion_refine.jsonl", ability())
