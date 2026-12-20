"""Contrast a query about the same day with fictional, future and incomplete evidence."""

from .link_data import INTRO, PEER, SUBJECT, TOGETHER, TOPIC, Link, example
from .timeline_variation import GIVEN, NAMES, value_for, variation
from .turn_perception import contextual


def contrast(rng):
    p = rng.random()
    if p < 0.63:
        return example(rng)
    if p < 0.72:
        story = variation(rng)
        return Link(
            rng.choice(
                ("还有件事，", "不是，我记得", "我之前说过，", "昨天他说", "我来纠正一下，", "等等，")
            )
            + story.text,
            0,
        )
    if p < 0.82:
        intro = rng.choice(
            (
                "想象一下",
                "写段故事，",
                "假如我想去",
                "那后来呢，",
                "故事里，",
                "你觉得",
                "请帮我安排",
                "计划一下，",
                "如果明天",
                "如果之后",
                "我希望有一天",
            )
        )
        text = rng.choice(
            (
                "这本书会被带去哪里",
                "她会上哪儿呢",
                "到了博物馆我该看哪件展品",
                "下次吃饭应该点什么菜",
                "我坐地铁该坐哪条线",
                "你准备怎么继续写",
                "你想让我做什么",
                "你喜欢什么时候去海边",
                "他们会带那只猫去哪儿",
                "上课那天你要讲什么故事",
                "骑士要去哪儿",
                "我们要去的房间叫什么",
                "主角看完书之后做了什么",
                "下一次你想吃啥",
                "我们得做什么准备",
                "他们那天去了什么地方",
                "该怎么改写那段话",
                "小狗把球放哪儿了",
            )
        )
        return Link(intro + text + rng.choice(("", "。", "？", "呢", "呀")), 0)
    if p < 0.87:
        # Fictional dialogue and corrections are not retrospective descriptions.
        return Link(
            rng.choice(
                ("那后来呢，", "咱们接着说，", "你刚才提到那天，", "那本书里说，", "故事发展到这里，")
            )
            + contextual(rng)[0],
            0,
        )
    target = rng.choice([0, 1, 2, 3, 5, 6, 7])
    place = value_for(rng, 2)
    person = (
        rng.choice(NAMES) + "".join(rng.choices(GIVEN, k=rng.randint(1, 3)))
        if rng.random() < 0.5
        else ""
    )
    actor = rng.choice(SUBJECT)
    together = rng.choice(PEER) + person + rng.choice(TOGETHER) if person else ""
    clause = (
        actor
        + together
        + rng.choice(("去", "到了", "去过", "去过一趟", "去了一回", "去了", "逛完", "去看了", "去逛了"))
        + place
    )
    when = rng.choice(
        (
            "的那回",
            "那阵子",
            "那会儿",
            "的那次",
            "的那天",
            "那一天",
            "那天",
            "那次",
            "的那一天",
            "那个时候",
        )
    )
    q = rng.choice(TOPIC[target])
    body = rng.choice(
        (
            clause + when + "，" + q,
            q + "来着？就" + clause + when,
            "想起来了吗？" + clause + when + "我" + q,
            clause + when + q,
            clause + when + "还记得我" + q,
        )
    )
    return Link(
        rng.choice(INTRO) + body + rng.choice(("", "？", "吗", "呢", "?")), 1, target, 4, place, person
    )
