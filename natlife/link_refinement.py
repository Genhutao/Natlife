"""Contrast social goals, object locations, nicknames and dated records in a shared encoder."""

from .link_data import PEER, TOGETHER, TOPIC, WHEN, Link
from .link_dialogue_data import (
    ENDINGS,
    NEGATIVE_ACTORS,
    PREFIX,
    SCENARIOS,
    STOP,
    sample,
)
from .timeline import symbols
from .timeline_data import VALUES
from .timeline_variation import GIVEN, NAMES
from .turn_curriculum import BOXES, ITEMS, PLACES

TONES = VALUES[4] + [
    "低落",
    "心情不太好",
    "不开心",
    "难受",
    "难过",
    "烦躁",
    "开心",
    "紧张",
    "慌",
    "孤单",
    "愧疚",
    "很开心",
    "害怕",
    "心情不好",
    "焦虑",
    "内疚",
    "担忧",
    "孤独",
    "不舒服",
    "兴奋",
    "委屈",
    "放松",
    "踏实",
    "生气",
    "欣慰",
    "失望",
    "沮丧",
    "感动",
    "生气",
    "兴奋",
    "惊喜",
    "后悔",
    "好多了",
    "很满足",
    "安心",
    "释然",
    "有些失望",
    "好受多了",
    "无聊",
    "郁闷",
    "放下心了",
    "不紧张了",
    "没事了",
    "放心了",
    "伤心",
]


def refine(rng):
    while True:
        r = one(rng)
        if len(list(symbols(r.text))) <= 94:
            return r


def one(rng):
    p = rng.random()
    if p < 0.5:
        r = sample(rng)
        if r.kind != 7:
            return r
        p = 0.99
    if p < 0.59:
        name = rng.choice(
            (
                "小",
                "小",
                "阿",
                "老",
                "大",
                "安",
                "宝",
                "小小",
                "小",
                "小",
                "木",
                "沐",
                "林",
                "阿",
                "铃",
                "秋",
                "青",
                "白",
                "周",
                "方",
                "大",
                "阿",
            )
        ) + "".join(
            rng.choices(
                GIVEN + "悦羽玉晚冬暖浅木灯雨天茶果水冰歌白玉河柔鹿", k=rng.choice((1, 1, 1, 2, 3))
            )
        )
        pre = rng.choice(
            PREFIX
            + (
                "我们叫你",
                "可不可以称呼你",
                "我能不能喊你",
                "我们先叫你",
                "我给你取名",
                "我想喊你",
                "那以后就叫你",
                "你要当",
                "可以请你演",
                "现在你是",
            )
        )
        left, right = rng.choice((("", ""), ("", ""), ("", ""), ("‘", "’"), ("「", "」"), ("“", "”")))
        post = rng.choice(ENDINGS) + rng.choice(STOP)
        if rng.random() < 0.23:
            return Link(pre + left + rng.choice(NEGATIVE_ACTORS) + right + post, 0)
        return Link(pre + left + name + right + post, 6, item=name)
    if p < 0.69:
        a = rng.choice(
            ITEMS
            + BOXES
            + [
                "指针",
                "本子",
                "笔",
                "它",
                "相框",
                "小刀",
                "相册",
                "筷子",
                "眼镜",
                "猫咪",
                "咖啡杯",
                "充电器",
                "首饰",
                "药盒",
            ]
        )
        b = rng.choice(
            PLACES
            + BOXES
            + [
                "茶几",
                "床头",
                "窗边",
                "门边",
                "花瓶",
                "客房",
                "柜子",
                "鞋架",
                "梳妆台",
                "阁楼",
                "窗台",
                "里屋",
            ]
        )
        form = rng.choice(
            (
                "{a}在{b}",
                "{a}就放在{b}",
                "把{a}放进了{b}",
                "{a}被搁在{b}",
                "{a}原先在{b}",
                "我把{a}收在{b}",
                "我把{a}移到{b}了",
                "{a}现在在哪儿",
                "{a}在哪个屋子里",
                "{a}在什么地方",
                "我在哪能找到{a}",
                "{a}在{b}吗",
                "{a}在哪个房间里",
                "{a}上次被我放哪了",
                "{a}快找不到了",
                "我把{a}放哪儿了",
                "他把{a}放哪了",
            )
        )
        return Link(
            rng.choice(("那", "请问", "刚刚", "之前", "今天", "我的", "", "", ""))
            + form.format(a=a, b=b)
            + rng.choice(STOP),
            0,
        )
    if p < 0.76:
        text = (
            rng.choice(
                (
                    "可以",
                    "能不能",
                    "可不可以",
                    "能",
                    "你可以",
                    "可以请你",
                    "你要不要",
                    "你能",
                    "你愿意",
                    "我想请你",
                    "要不然",
                    "想让你",
                    "你会不会",
                    "来",
                )
            )
            + rng.choice(("当", "成为", "做", "当作", "担任", "当一回", "试着做", "做一名", "做一下"))
            + rng.choice(("我的", "我一个", "一名", "我的", "我们的", "我", "一个", ""))
            + rng.choice(
                (
                    "朋友",
                    "情绪搭子",
                    "好搭档",
                    "聊天伙伴",
                    "伙伴",
                    "聊天搭子",
                    "听众",
                    "知己",
                    "搭档",
                    "朋友",
                    "同事",
                    "老师",
                    "好朋友",
                    "恋人",
                    "恋爱对象",
                    "情绪伙伴",
                    "陪伴者",
                    "玩伴",
                    "学习搭子",
                    "倾听者",
                    "陪练",
                    "好友",
                    "精神支柱",
                    "情感顾问",
                    "情感专家",
                    "情感搭子",
                    "情绪伴侣",
                    "倾诉对象",
                    "情感陪伴",
                    "同桌",
                    "同伴",
                )
            )
        )
        return Link(text + rng.choice(ENDINGS) + rng.choice(STOP), 0)
    if p < 0.86:
        value = "".join(
            rng.choices(GIVEN + "荷明桃沙璃河水壹雪月亮星春绿茶", k=rng.randint(1, 5))
        ) + rng.choice("园洲店馆阁院校江峰山岛镇村坡楼湾林河街厅庄亭")
        person = (
            rng.choice(NAMES) + "".join(rng.choices(GIVEN, k=rng.randint(1, 3)))
            if rng.random() < 0.24
            else ""
        )
        together = rng.choice(PEER) + person + rng.choice(TOGETHER) if person else ""
        target = rng.choice([0, 1, 2, 3, 5, 6, 7])
        subject = rng.choice(("", "我", "我", "我", "那回我", "还记得我", "咱们", "那次"))
        question = (
            subject
            + together
            + rng.choice(("去", "去过", "去", "去了", "逛了", "在", "到", "去逛", "走到", "去看过"))
            + value
            + rng.choice(WHEN)
            + rng.choice(("", "，", "我", "，我", "还记得", "，那天"))
            + rng.choice(TOPIC[target])
        )
        return Link(question + rng.choice(STOP), 1, target, 4, value, person)
    tone = rng.choice(TONES)
    pre = rng.choice(
        (
            "我",
            "今天我",
            "今天",
            "我最近",
            "我心里",
            "心情",
            "我觉得",
            "我感觉",
            "刚才我",
            "说真的，",
            "我现在",
            "其实我",
            "此刻我",
            "突然",
            "今天心情",
            "我现在感觉",
            "昨天我",
            "昨天",
            "现在",
            "我很",
            "昨天我感到",
            "我今天",
            "前天我",
            "我有点",
            "真的",
            "我",
            "",
        )
    ) + rng.choice(
        (
            "现在",
            "非常",
            "好",
            "很",
            "还有点",
            "变得",
            "真的",
            "还有些",
            "有点",
            "有些",
            "很",
            "有那么点",
            "挺",
            "特别",
            "",
            "",
            "",
            "",
        )
    )
    suffix = rng.choice(("", "啊", "呢", "呀", "啦", "的", "", "了", "")) + rng.choice(STOP)
    if rng.random() < 0.18:
        return Link(rng.choice(SCENARIOS) + pre + tone + suffix, 0)
    return Link(pre + tone + suffix, 7, item=tone)
