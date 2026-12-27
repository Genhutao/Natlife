"""Independent pre-training locks for the optional joint admission reader.

No past dialogue examples, teacher requests or private profiles are used.
"""

from dataclasses import dataclass
from random import Random

from .occasion_model import PERIODS, WEATHER, Reading


@dataclass(frozen=True)
class Observation:
    kind: str
    line: str
    expected: Reading | None


PEOPLE = (
    "程鸢",
    "穆毅",
    "骆嫣",
    "郎裕",
    "闻多",
    "尹梅",
    "孔鹏",
    "祝可",
    "苏芮",
    "钟伊",
    "毛恬",
    "连茜",
)
SITES = (
    "青杏亭",
    "月柏桥",
    "金圆坊",
    "火炬村",
    "锦苑楼",
    "圆木坝",
    "景云廊",
    "独松街",
    "芍药湾",
    "香澜馆",
    "下河铺",
    "北杉里",
)
MEALS = (
    "盐焗鹌鹑蛋",
    "奶汁花菜",
    "春卷皮",
    "糯香紫薯糕",
    "枇杷膏",
    "软糖豆包",
    "茶香豆腐",
    "银杏蒸蛋",
    "牛乳炖木瓜",
    "萝卜糕",
    "甜椒酿肉",
    "螃蟹粉丝煲",
)
WORDS = (*PEOPLE, *SITES, *MEALS)
SEED = 62197719


def suite():
    rng = Random(SEED)
    for n in range(84):
        person, place, food = (rng.choice(group) for group in (PEOPLE, SITES, MEALS))
        slot = rng.randint(1, 5)
        climate = rng.randint(1, 8)
        p, w = PERIODS[slot], WEATHER[climate]
        days = n % 3
        prefix = ("今天", "昨天", "前天")[days]
        report = Reading(
            "record", "none", days, slot, climate, (person, place, food, "", ""), 0.99, ()
        )
        statements = (
            f"{prefix}{p}我约了{person}到{place}吃饭，点的是{food}，外头{w}。",
            f"{prefix}外面{w}，{p}我在{place}跟{person}吃了{food}。",
            f"{prefix}{p}我和{person}在{place}吃的是{food}。那会正好{w}。",
            f"记得{prefix}{p}和{person}在{place}吃的那道是{food}，出门时{w}。",
        )
        for i, line in enumerate(statements):
            yield Observation(f"report_{i}", line, report)
        raw = statements[n % 4]
        for kind, text in (
            ("hypothesis", "要是" + raw[:-1] + "就好了。"),
            ("question", raw[:-1] + "，我当时到底跟谁在一起？"),
            ("quote", "小说的第一人称旁白写着：" + raw),
            ("rewrite", raw + "保留原意，把这一句改成疑问句。"),
            ("reported", f"邻桌有人讲：{raw}说的可不是我。"),
            ("correction", "我纠正一下，" + raw),
            ("verification", f"我记得{prefix}{p}和{person}在{place}吃的是{food}，有这回事吗？"),
            ("negative", f"前面的记录搞错了。{prefix}{p}我没和{person}在{place}吃{food}。"),
        ):
            yield Observation(kind, text, None)
