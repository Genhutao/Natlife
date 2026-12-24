"""Separate performance directions from a change in tone, retry or silence.

The attitude encoder sees many bare prohibitions. Pair them with the
same subject and scope so it can defer to casting on unseen directives.
"""

from .response_floor_fit import NAME as PARENT
from .response_floor_fit import replay
from .response_tone_fit import run
from .role_entry_fit import CASES
from .role_entry_intent import examples

NAME = "n1_response_stage"
DEV = set(CASES) | {
    "别演了",
    "别演了，好吗",
    "没让你回来呀",
    "我没说让你退出",
    "我不想说话了",
    "不要演了",
    "我记得你昨天扮演了小猫",
    "这次麦克风交给你了，下个话题由你来提。",
    "好啦，别闹，认真算",
    "请先结束这个角色",
    "你别演啦",
    "你别跟我装了",
    "不要演小猫",
    "别闹了，认真算",
    "先别回答，五加八",
}


def contrast(r):
    yield from replay(r)
    for _ in range(12200):
        t, k = examples(r)
        if k != "pass" and t not in DEV and ("演" in t or "扮" in t or "角色" in t or "退出" in t):
            yield t, "unrelated"
    p = lambda s: r.choice(s.split("|"))
    for _ in range(5200):
        h = p(
            "||||||||你|你就|你先|请你|这次|好啦，|好了|麻烦|麻烦你|小猫，|反派，|骑士，|现在|我们先|先|暂时|你可|先请你|好吧，|今天就|那|那就|算了，|暂时就|我说|都|喂，|先说好，"
        )
        e = p(
            "||||||呀|啦|吧|哦|了|了吧|了|了|了呀|了啊|啦喵|啊|了行吗|了好吗|了可以吗|了行不行|了好不好|嘛|。|！|喵|嘛喵|呗|了哈"
        )
        neg = p(
            "别|别|别|先别|别再|不要|不用|不|不许|别继续|不要继续|先不要|先不|不必再|不用再|不需要|现在不要|别接着|别再继续|不要再|不准|可不可以别"
        )
        for act, k in [
            (
                p(
                    "演|演|演|扮演|扮|演戏|表演|扮角色|演下去|演这个角色|扮演了|演角色|演这个|假装|演了|扮演我|演这段戏|演小猫|演反派|出戏|停演|结束扮演|跳出角色|退出|退出扮演|退出角色|停下表演|回来|演骑士|暂停表演|停下角色扮演|结束演出"
                ),
                "unrelated",
            ),
            (
                p(
                    "胡闹|淘气|调皮|闹|捣蛋|耍赖|卖萌|开玩笑|撒娇|敷衍我|耍宝|跟我闹|逗我|捣乱|开这种玩笑|玩了|贫嘴|瞎闹|说笑|跟我玩|糊弄我|打趣我|皮|闹我|傲娇"
                ),
                "serious",
            ),
            (
                p(
                    "出门|走|吃|担心|提那件事|想了|坐车|跑|去|过来|带它走|聊他|去公园|装样子|伤心|想太多|爱我|讨厌我|提这个|觉得难过|打扰他|害怕|吃东西|打我|说我坏话|做饭|紧张|改名字|叫我小猫|这样想|问他"
                ),
                "unrelated",
            ),
        ]:
            t = h + neg + act + e
            if t not in DEV:
                yield t, k


if __name__ == "__main__":
    run(
        seed=771245,
        steps=2500,
        name=NAME,
        parent=PARENT,
        extra=contrast,
        rate=0.00022,
        sources=(
            "response_register_fit.py",
            "response_floor_fit.py",
            "response_stage_fit.py",
            "role_entry_intent.py",
            "role_entry_hold.py",
            "role_entry_context.py",
            "role_entry_turn.py",
            "role_entry_data.py",
        ),
    )
