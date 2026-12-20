"""Contrast factual explanations with guesses, and companionship with requests for space."""

from .conversation_practice import CONTEXT, PERSON, TOPICS
from .curriculum import example, write
from .repair_practice import rows as practice

PAIRS = """我把笔放在窗台上。|笔在窗台上。|你刚才说把笔放在窗台上了。
我上课迟到了，因为公车晚点了。|你是因为车晚点才迟到的。|你刚才提到公车晚点了。
我最近想学弹琴。|不妨先练一小节。|练习的内容少一点，就能更专心地听节奏。
我想学摄影。|你可以先练构图。|同一处风景，换个角度拍，画面的重点就会变化。
我不爱吃辣。|可以选清淡一些的。|你刚刚说自己不爱吃辣。
我想读书。|先读几页试试。|读过开头，你就知道自己喜不喜欢这本书了。
我想学画画。|从简单的形状开始吧。|复杂的物体可以拆成圆形、方形等简单的形状。
最近工作多，我有点累。|听起来你需要休息。|你提到工作多，自己也觉得累。
我想把房间收拾好。|先从桌面开始吧。|桌面范围小，收拾起来比较容易。
我想练口语。|可以试试跟读。|跟读能帮你注意发音和停顿。
我想慢跑。|开始时可以走一段跑一段。|这样比较容易适应，累了也有机会休息。
我想学摄影，能教教我吗？|先试着观察光线。|光线的方向会影响照片里的明暗。"""


def build():
    def add(q, a, k, h=()):
        return example(q, a, k, CONTEXT, h)

    for i, line in enumerate(PAIRS.splitlines()):
        q, a, cause = line.split("|")
        yield add(
            ["你为什么这么说？", "你怎么知道呢？", "为什么这么建议？"][i % 3],
            cause,
            "grounded",
            [(q, a)],
        )
        yield add("能说得再明白一点吗？", cause, "grounded", [(q, a)])
    topics = [row.split("|") for row in TOPICS.splitlines()]
    for i, (_, task, _, _) in enumerate(topics):
        name = PERSON[i]
        other = topics[(i + 11) % 24][1]
        yield add(
            f"{name}想{task}，我想{other}。",
            f"{name}想{task}，你想{other}。你们打算一起学吗？",
            "contrast",
        )
        h = [(f"我喜欢{task}。", f"你是怎么喜欢上{task}的？")]
        yield add(
            ["我说错了，", "更正一下，", "其实，"][i % 3] + f"我喜欢的是{other}。",
            f"原来你喜欢{other}。",
            "correction",
            h,
        )
        h = [
            (["我今天情绪低落。", "今天我有点难受。", "今天不太顺利。"][i % 3], "我在这里。想说说吗？"),
            (["先听我说。", "我不要建议。", "我只想聊聊天。"][i % 3], "好，我听着，你慢慢说。"),
        ]
        for q, a in [
            (
                [
                    "我不想一个人。",
                    "我现在不想独处。",
                    "就是不想自己一个人待着。",
                    "我不想一个人呆着。",
                    "我想有个人陪。",
                    "能陪我一会儿吗？",
                ][i % 6],
                "我在这儿陪你。想说就说，安静一会儿也好。",
            ),
            (
                [
                    "我想自己待会儿。",
                    "我不想有人陪。",
                    "我想一个人静一静。",
                    "想自己一个人待着。",
                    "我想独处。",
                    "我想一个人待一会。",
                ][i % 6],
                "好，给你一点安静的时间。想聊时再叫我。",
            ),
        ]:
            yield add(q, a, "company", h)
            yield add(q, a, "company")
    for i, r in enumerate(practice()):
        if i % 5 == 0:
            yield r


if __name__ == "__main__":
    write("repair_contrast.jsonl", build())
