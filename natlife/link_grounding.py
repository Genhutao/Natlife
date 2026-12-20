"""Supervise ordinary calendar reads, writes, follow-ups and competing non-memory tasks."""

from .link_data import PEER, SINGLE, TOGETHER, TOPIC, WHEN, Link
from .link_variation import contrast
from .speaker_data import draw
from .timeline import symbols
from .timeline_data import example
from .timeline_variation import GIVEN, NAMES, value_for, variation
from .turn_perception import contextual


# 0 elsewhere, 1 link, 2 missing peer, 3 missing anchor, 4 write, 5 direct question.
def choose(rng):
    p = rng.random()
    if p < 0.29:
        r = contrast(rng)
        if r.kind != 0:
            return r
        # Fall through to typed negative/positive examples to avoid contradictory labels.
    if 0.29 <= p < 0.48:
        s = rng.choice((example, variation))(rng)
        return Link(s.text, 5 if s.ask else 4)
    if 0.48 <= p < 0.57:
        subject = rng.choice(
            ("我", "我昨天", "今天我", "刚刚我", "我这次", "我今天", "上次我", "我之前", "昨天我", "")
        )
        t = rng.randrange(3, 8)
        value = value_for(rng, t - 2)
        action = rng.choice(SINGLE[t - 3]).format(v=value)
        if t == 3:
            action += rng.choice(("出门", "上班", "回家", "去公司", "去上班", "去学校", ""))
        return Link(subject + action + rng.choice(("。", "啊", "来着", "", "啦", "呢")), 4)
    if 0.57 <= p < 0.67:
        place = value_for(rng, 2)
        name = (
            rng.choice(NAMES) + "".join(rng.choices(GIVEN, k=rng.randint(1, 3)))
            if rng.random() < 0.45
            else ""
        )
        peer = rng.choice(PEER) + name + rng.choice(TOGETHER) if name else ""
        target = rng.choice((0, 1, 2, 3, 5, 6, 7))
        text = (
            rng.choice(
                (
                    "那回",
                    "那次",
                    "就是那次",
                    "上次",
                    "我记得上回",
                    "之前",
                    "上回我",
                    "我和朋友上回",
                    "之前那回",
                    "那次咱们",
                )
            )
            + peer
        )
        text += (
            rng.choice(("去了", "去", "去过", "到过", "去了趟", "到了", "逛完"))
            + place
            + rng.choice(WHEN)
        )
        text += (
            rng.choice(("", "，", "，我", "我"))
            + rng.choice(TOPIC[target])
            + rng.choice(("？", "呢", "呀", ""))
        )
        return Link(text, 1, target, 4, place, name)
    if 0.67 <= p < 0.74:
        text = rng.choice(
            (
                "之后呢，",
                "剧情里，",
                "接下来",
                "然后",
                "继续故事，",
                "你能编个故事吗，",
                "你觉得",
                "再编一下，",
                "再往前想，",
                "如果有一天",
            )
        )
        text += rng.choice(
            ("小孩", "他", "那个人", "猫咪", "小狐狸", "兔子", "魔法师", "怪物", "你", "这时候他")
        )
        text += rng.choice(("会不会", "会", "打算", "准备", "还想", "接下来要", "要不要"))
        text += rng.choice(
            (
                "去哪儿",
                "把书放哪儿",
                "和我去海边",
                "带她去哪里",
                "去做点什么",
                "把大家带去哪里",
                "看什么书",
                "把礼物送去哪里",
                "带走什么",
                "吃什么",
                "把笔放哪里",
            )
        )
        return Link(text + rng.choice(("呢", "？", "呢？", "啊", "")), 0)
    text, label, *rest = rng.choice((contextual, draw))(rng)
    return Link(text, {"time_write": 4, "time_ask": 5}.get(label, 0))


def grounded(rng):
    while True:
        sample = choose(rng)
        if len(list(symbols(sample.text))) <= 94:
            return sample
