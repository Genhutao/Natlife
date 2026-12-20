"""Supervision for personal event attributes. Only the trainer imports these phrases."""

from dataclasses import dataclass

from .episode_train import AGES, FOOD, ORDINARY, PEERS, SLOTS, STRONG
from .timeline import OUTSIDE, UNSPECIFIED


@dataclass
class Story:
    text: str
    field: int
    age: int
    item: str = ""
    cue: str = ""
    vivid: bool = False
    ask: bool = False

    @property
    def flags(self):
        return (bool(self.item), self.vivid, bool(self.cue), self.ask)


# 3 meals, journey, visited place, activity, mood, reading.
VALUES = [
    FOOD[:-10]
    + [
        "韭菜盒子",
        "鸡蛋灌饼",
        "凉拌黄瓜",
        "山药排骨汤",
        "紫菜蛋花汤",
        "葱油拌面",
        "火腿三明治",
        "煎饺",
        "粥和牛奶",
    ],
    "地铁 出租车 自行车 共享单车 飞机 校车 火车 高铁 公交车 轮船 大巴 快车 有轨电车 小汽车".split(),
    "公园 博物馆 公司 图书馆 便利店 菜市场 展览馆 体育场 书店 学校 江边 美术馆 百货商场 电影院".split(),
    "看展 摄影 跑步 读书 下棋 画画 打羽毛球 复习数学 学游泳 骑车 做饭 散步 练琴 写代码".split(),
    "开心 难过 沮丧 激动 紧张 兴奋 伤心 不安 害怕 生气 失落 平静 焦虑 放松 难受 委屈".split(),
    "追风筝的人 西游记 数学之美 城南旧事 朝花夕拾 飞鸟集 小王子 围城 活着 边城 童年 骆驼祥子".split(),
]
PHRASES = [
    (
        [
            "{t}我{p}吃了{x}。",
            "我{t}{p}吃的是{x}。",
            "{t}{p}吃了{x}。",
            "{t}我{p}点了{x}。",
            "{t}{p}我吃了{x}。",
            "我在{t}{p}点了{x}。",
            "我记得{t}{p}吃了{x}。",
            "{t}，我{p}吃了{x}。",
            "{t}我{p}吃的就是{x}。",
            "{t}{p}我吃了份{x}。",
            "{t}实际吃的是{x}。",
        ],
        [
            "{t}我{p}吃了什么",
            "我{t}{p}吃的啥",
            "{t}{p}点了什么",
            "{t}我{p}吃了啥",
            "{t}{p}吃的是什么",
            "{t}{p}吃的是啥",
            "{t}那顿{p}吃的啥",
            "{t}吃了什么东西",
            "{t}我{p}吃的什么",
        ],
    ),
    (
        [
            "我{p}坐{x}去上班了。",
            "那天出行我{p}选了{x}。",
            "我{p}乘{x}出门。",
            "{p}回家的交通工具是{x}。",
            "我{p}搭了{x}。",
        ],
        [
            "我{p}坐什么去的",
            "我{p}是怎么出行的",
            "{p}用了哪种交通工具",
            "{p}坐什么车回家的",
            "我{p}怎么去上班的",
        ],
    ),
    (
        [
            "我{p}去了{x}。",
            "我{p}逛了{x}。",
            "{p}最后到的地方是{x}。",
            "那天我{p}到了{x}。",
            "{p}目的地是{x}。",
        ],
        ["我{p}去了哪儿", "我{p}去哪里了", "我{p}逛了什么地方", "{p}到哪了", "我{p}最后去了哪里"],
    ),
    (
        [
            "我{p}在{x}。",
            "我{p}做的事情是{x}。",
            "{p}主要活动是{x}。",
            "我{p}花了一天时间{x}。",
            "那天我{p}忙着{x}。",
        ],
        ["我{p}做了什么", "我{p}干了点啥", "{p}有什么活动", "我{p}当时在忙什么", "我{p}在做什么"],
    ),
    (
        [
            "我那会儿{p}感到{x}。",
            "我{p}心情很{x}。",
            "我{p}觉得很{x}。",
            "我{p}有点{x}。",
            "我{p}当时的感受是{x}。",
        ],
        [
            "我的心情{p}怎么样",
            "我{p}感觉如何",
            "我{p}是什么心情",
            "我{p}当时情绪如何",
            "我{p}心里什么感受",
        ],
    ),
    (
        [
            "我{p}读了《{x}》。",
            "我{p}看完了{x}这本书。",
            "我{p}读的书是{x}。",
            "我{p}翻了翻《{x}》。",
            "我{p}看的书叫{x}。",
        ],
        ["我{p}读的哪本书", "我{p}看了什么书", "我{p}读了哪本", "我{p}看的书叫什么", "我{p}在读什么书"],
    ),
]


def day_text(rng, age, query):
    if age == UNSPECIFIED or (age == 0 and not query and rng.random() < 0.77):
        return ""
    if age == OUTSIDE:
        return str(rng.randrange(32, 120)) + "天前"
    return rng.choice((*AGES.get(age, ()), str(age) + "天前"))


def example(rng):
    field = rng.randrange(8)
    domain = max(0, field - 2)
    t = rng.choice(SLOTS[field]) if field < 3 else ""
    ask = rng.random() < 0.45
    age = (
        rng.choice(
            [
                0,
                1,
                2,
                7,
                24,
                UNSPECIFIED,
                OUTSIDE,
                rng.randrange(32),
                rng.randrange(32),
                rng.randrange(32),
            ]
        )
        if ask
        else rng.choice([0, 0, 0, 0, 0, 0, 1, 2, rng.randrange(32)])
    )
    day = day_text(rng, age, ask)
    person = (
        rng.choice(PEERS[:-7] + ["堂兄", "姑姑", "一位同学", "周教练", "阿雨", "邻家姐姐", "陈老师"])
        if rng.random() < 0.63
        else ""
    )
    if person and rng.random() < 0.4:
        person = "".join(
            rng.choices(
                "春芝晴微露蓝瑞可青黎湖茶霖天舒墨果树宝松晓陆初禾诺京木夏林", k=rng.randint(1, 4)
            )
        )
    p = (
        rng.choice(["跟", "和", "陪", "与"]) + person + rng.choice(["一起", "一起", "一块儿", "一道"])
        if person
        else ""
    )
    if ask:
        body = rng.choice(PHRASES[domain][1]).format(t=t, p=p)
        lead = rng.choice(
            [
                "",
                "我记得",
                "回忆一下，",
                "还记得",
                "你知道",
                "帮我想想，",
                "想想看，我",
                "还记得我",
                "能回忆起我",
                "能想起来",
                "我",
                "你记不记得我",
                "你还记得",
                "我想知道",
                "那你说说",
            ]
        )
        text = lead + day + body + rng.choice(["？", "吗？", "呀？", "呢", "？", "?", ""])
        return Story(text, field, age, cue=person if p in body else "", ask=True)
    vivid = rng.random() < 0.31
    intro = rng.choice(
        STRONG + ("我印象非常深，", "那天吵得很凶。", "真的刻骨铭心。", "终身难忘。", "这次冲突很激烈。")
        if vivid
        else ORDINARY + ("其实，", "记错了，", "更正一下，", "不对，", "等等，", "后来，", "")
    )
    if age != 0 and intro == "今天，":
        intro = ""
    food = rng.choice(VALUES[domain])
    if rng.random() < 0.36:
        food = "".join(
            rng.choices(
                "茉红可茶蓝宝雪空湖云香夏米鱼青汤雨燕海秋星城市书车玉梅桃木春光丽川风",
                k=rng.randint(1, 8),
            )
        )
    body = rng.choice(PHRASES[domain][0]).format(t=t, p=p, x=food)
    noise = rng.random() < 0.23
    if noise:
        body = (
            rng.choice(
                ["假如", "我只是打算", "计划是", "我本来想", "要是", "如果", "没发生的事是", "原本打算"]
            )
            + body
        )
        if domain == 0 and rng.random() < 0.66:
            body = rng.choice(
                [
                    "{t}我计划{p}吃{x}。",
                    "{t}我想{p}吃{x}。",
                    "{t}我没{p}吃{x}。",
                    "{t}打算{p}点{x}。",
                    "{t}要不要{p}吃{x}？",
                    "{t}我想过{p}吃{x}，但没吃。",
                    "{t}我准备要{p}吃{x}。",
                ]
            ).format(t=t, p=p, x=food)
    return Story(
        intro + day + body,
        field,
        age,
        item="" if noise else food,
        cue=person if p in body else "",
        vivid=vivid,
    )


def unrelated(rng):
    return Story(
        rng.choice(
            [
                "最近怎么样？",
                "我在听。",
                "请扮演一只小猫",
                "谢谢你！",
                "小明说你很难过。",
                "今天天气不错。",
                "你爱我吗？",
                "能帮我写一封信吗？",
                "我不想再说这件事。",
                "我昨天就没吃饭。",
                "现在几点？",
                "我要睡觉了。",
                "这是一本什么书？",
                "推荐一道菜吧。",
            ]
        ),
        -100,
        -100,
    )
