"""A reported event, an unanswered question and an offer to a character are different acts."""

from .everyday_lessons import sample as day
from .exchange_lessons import _DOMAINS, _NAMES, _THINGS, _question, _statement
from .felt_lessons import sample as mood
from .prop_curriculum import HUES
from .stance_training import choose


def event(rng):
    p = rng.random()
    if p < 0.16:
        row = day(rng)
        return (row.question if rng.random() < 0.49 else row.turns[0]), "plain", ""
    if p < 0.26:
        return mood(rng).text, "plain", ""
    label = rng.choice(tuple(_DOMAINS)) if rng.random() < 0.52 else "送"
    item = rng.choice(_THINGS[label])
    if rng.random() < 0.49:
        item = item[0] + rng.choice(HUES) + item[1:]
    target = item[1:]
    who, other = rng.sample(_NAMES, 2)
    subject, receiver = rng.choice(
        [
            ("我", "你"),
            ("我", "你"),
            ("你", "我"),
            ("我", who),
            (who, "你"),
            (who, other),
            (who, "我"),
            ("你", who),
        ]
    )
    if rng.random() < 0.36:
        question = _question(rng, label, (subject, receiver, item), rng.randrange(3))
        return question, "plain", ""
    actual = subject == "我" and receiver == "你"
    implicit = subject == "我" and rng.random() < 0.45
    if rng.random() < 0.4:
        sender = "" if implicit else subject
        pattern = rng.choice(
            [
                f"{sender}把{target}{label}给了{receiver}",
                f"{sender}给{receiver}{label}了{target}",
                f"{sender}把一{item}{label}给{receiver}",
                f"{sender}{label}给{receiver}的东西是{target}",
                f"{target}是{subject}{label}给{receiver}的",
                f"{sender}刚给{receiver}{label}了个{target}",
            ]
        )
        text = (
            choose(rng, "其实|昨天|刚才|对了，|你看|然后|跟你说一声|||")
            + pattern
            + choose(rng, "了|哦|啊|啦|。|呢|||")
        )
    else:
        lead = choose(rng, "其实|刚才|哦对了，|那会儿|今天|诶，|刚刚|||")
        text, _ = _statement(rng, label, (subject, receiver, item), lead, implicit=implicit)
    return (text, "gift", target) if actual and label in ("送", "带") else (text, "plain", "")
