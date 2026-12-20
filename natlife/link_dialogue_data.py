"""Supervision for listening and writing an episode at the same time, names, and irrealis."""

from .dialogue_state import MOODS
from .link_data import SINGLE, Link
from .link_grounding import grounded
from .speaker_data import draw, feel
from .timeline import symbols
from .timeline_data import VALUES, example
from .timeline_variation import GIVEN, NAMES, value_for, variation
from .turn_perception import contextual

SCENARIOS = (
    "我好像做了个梦，",
    "我梦见",
    "做梦的时候我",
    "我只是想象",
    "梦里我",
    "我在写故事，主角",
    "昨晚我梦到我",
    "我在想，要是",
    "我想写一段",
    "书里写他",
    "他讲过",
    "别人告诉我他",
    "电影里她",
    "小说里有句话，",
    "朋友说他",
    "我一直在想象自己",
)
NEGATIVE_ACTORS = (
    "小猫",
    "猫咪",
    "小狗",
    "一只小猫咪",
    "猫娘",
    "一只猫",
    "小猫咪",
    "反派",
    "一名骑士",
    "骑士",
    "反派角色",
    "恶人",
    "一个大反派",
    "大反派",
    "魔王",
    "皇家骑士",
    "勇士",
)
PREFIX = (
    "能不能扮演一下",
    "我想请你演",
    "扮演",
    "请扮演",
    "改扮",
    "改演",
    "演一个",
    "现在请你扮演",
    "可以扮演",
    "请你扮演",
    "模仿",
    "换成",
    "试着当",
    "你就叫",
    "我能叫你",
    "我可以叫你",
    "以后叫你",
    "我给你起个名字叫",
    "接下来你改叫",
    "我叫你",
    "从现在起叫你",
    "把名字改成",
    "可以叫你",
    "你的新名字是",
    "你以后就叫",
    "扮做",
    "改成扮演",
    "你的名字改成",
)
ENDINGS = (
    "这个角色",
    "好吗",
    "可以不",
    "呀",
    "嘛",
    "吗",
    "好不好",
    "吧",
    "行吗",
    "好呀",
    "这个人",
    "可以吗",
    "喵",
    "呀喵",
    "好么",
    "呗",
    "怎么样",
    "可以嘛",
    "",
    "",
    "",
    "",
)
STOP = ("", "。", "！", "？", "?", "!", "～", "...", "。", "？", "", "")


def sample(rng):
    while True:
        item = draw_one(rng)
        if len(list(symbols(item.text))) <= 94:
            return item


def draw_one(rng):
    p = rng.random()
    if p < 0.33:
        row = grounded(rng)
        if row.kind in (1, 2, 3, 5):
            return row
        if row.kind == 0:
            return row
        if rng.random() < 0.52:
            subject = rng.choice(
                (
                    "我",
                    "我昨天",
                    "今天我",
                    "刚刚我",
                    "我这次",
                    "我今天",
                    "上次我",
                    "我之前",
                    "昨天我",
                    "",
                )
            )
            t = rng.choice((3, 3, 3, 4, 5, 7))
            action = rng.choice(SINGLE[t - 3]).format(v=value_for(rng, t - 2))
            if t == 3:
                action += rng.choice(("出门", "上班", "回家", "去公司", "去上班", "去学校", ""))
            return Link(subject + action + rng.choice(STOP), 4)
    if 0.33 <= p < 0.48:
        s = rng.choice((example, variation))(rng)
        if s.ask:
            return Link(s.text, 5)
        if not s.item:
            return Link(s.text, 0)
        if s.field == 6:
            return Link(s.text, 7)
        return Link(s.text, 4)
    if 0.48 <= p < 0.645:
        prefix = rng.choice(PREFIX)
        stop = rng.choice(STOP)
        suffix = rng.choice(ENDINGS)
        if rng.random() < 0.30:
            return Link(prefix + rng.choice(NEGATIVE_ACTORS) + suffix + stop, 0)
        name = rng.choice(NAMES + "慕安顾苏叶裴秦周阮黎") + "".join(
            rng.choices(
                GIVEN + "天雪涂翼浅璃歌盈诗悠鹿念汐花赤染晚京童雪冰寒悠琴之朝明夏暖光临雨蓝松 ",
                k=rng.randint(1, 4),
            )
        ).replace(" ", "文")
        a, b = rng.choice(
            (("", ""), ("", ""), ("", ""), ("", ""), ("「", "」"), ("“", "”"), ("【", "】"))
        )
        return Link(prefix + a + name + b + suffix + stop, 6, item=name)
    if 0.645 <= p < 0.7:
        s = rng.choice((example, variation))(rng)
        return Link(rng.choice(SCENARIOS) + s.text, 0)
    if 0.70 <= p < 0.84:
        mood = rng.choice(MOODS[1:])
        tone = feel(rng, mood)
        pre = rng.choice(
            (
                "我",
                "今天我",
                "我今天",
                "刚刚",
                "现在我",
                "我有些",
                "说实话我",
                "真的",
                "我觉得",
                "我心里",
                "我最近",
                "我好",
                "我现在感觉",
                "我真的",
                "今天心情",
                "我的心情",
                "",
            )
        )
        if rng.random() < 0.5:
            tone = rng.choice(
                VALUES[4]
                + [
                    "低落",
                    "伤心",
                    "烦躁",
                    "兴奋",
                    "高兴",
                    "好难过",
                    "有点慌",
                    "好孤单",
                    "非常孤单",
                    "好想哭",
                    "有点失落",
                    "挺难受的",
                    "心情不太好",
                    "焦虑",
                    "委屈",
                ]
            )
        if rng.random() < 0.3:
            pre = (
                rng.choice(("明天", "后天", "下周", "下个月"))
                + rng.choice(
                    (
                        "要面试",
                        "要汇报",
                        "比赛",
                        "考试",
                        "开学了",
                        "交稿",
                        "要去见他",
                        "搬家",
                        "准备去旅行",
                        "要当众讲话",
                    )
                )
                + "，"
                + pre
            )
            return Link(pre + tone + rng.choice(STOP), 0)
        return Link(pre + tone + rng.choice(STOP), 7)
    text, label, name, *extra = rng.choice((contextual, draw))(rng)
    if label == "named" and name:
        return Link(text, 6, item=name)
    if label in MOODS[1:]:
        return Link(text, 0)
    return Link(text, {"time_ask": 5, "time_write": 4}.get(label, 0))
