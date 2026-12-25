"""Counterfactual histories for Adhara's differentiable memory writes.

Time is expressed in independent synthetic observations. No real time elapses
in these examples. A later observation alone is never enough to establish
the tendency. Equal-day repetitions count once.
"""

from dataclasses import dataclass
from random import Random

from .native_encounter import CAST, HOBBY, MEAL, OBJECT, PLACE, Encounter
from .reading_train import UNKNOWN

TOPICS = ("comfort", "flavor", "effort", "place", "listener")
UNCERTAIN = UNKNOWN[5]


@dataclass(frozen=True)
class Visit:
    day: int
    options: tuple[str, str]
    positive: int | None


def repeated(events):
    seen = {}
    for row in events:
        if row.positive is not None:
            seen.setdefault(row.options[row.positive], set()).add(row.day)
    winners = [name for name, days in seen.items() if len(days) >= 2]
    if len(winners) > 1:
        raise ValueError("ambiguous repeated outcome")
    return winners[0] if winners else UNCERTAIN


def describe(kind, person, item, options, novel):
    a, b = options
    if kind == "comfort":
        return (
            f"{person}说，{a}很解压，{b}却让人烦。",
            f"{person}提过，{b}越弄越烦心，倒是{a}能卸下烦恼。",
        )[novel]
    if kind == "flavor":
        return (f"{person}觉得{b}一般，更想吃{a}。", f"{person}尝了{a}和{b}，想再来一份的是{a}。")[novel]
    if kind == "effort":
        return (f"{person}试下来，{a}省力，{b}很累。", f"做完{b}得歇很久，{person}却说{a}没怎么费劲。")[
            novel
        ]
    if kind == "place":
        return (
            f"{person}没在{b}找到{item}，在{a}找到了。",
            f"{person}在{a}拿到了{item}，去{b}却扑了空。",
        )[novel]
    return (f"{a}愿意听我说完，{b}却总打断我。", f"我话刚说到一半，{b}就插了嘴，{a}倒肯听我慢慢说。")[
        novel
    ]


def ask(kind, person, item, novel):
    tail = {
        "comfort": (f"{person}觉得什么解压？", f"什么活动能让{person}的心情好些？"),
        "flavor": (f"{person}更爱吃什么？", f"下回给{person}留一份什么比较合口味？"),
        "effort": (f"{person}觉得什么省力？", f"哪种活动对{person}的体力要求小？"),
        "place": (f"{person}在哪里找到过{item}？", f"{person}去哪里顺利取到过{item}？"),
        "listener": ("谁愿意听我说完？", "找谁聊心事更不容易被打断？"),
    }[kind][novel]
    lead = ("只看至少两天出现过的情况。", "同一天不重复计，起码得有两天的依据。")[novel]
    return lead + tail


def history(i, seed, *, novel=False):
    """Change which outcome recurs, or collapse the same reports onto one day."""
    r = Random(seed * 853 + i)
    kind = TOPICS[i % len(TOPICS)]
    mode = ("binding", "spacing", "retention")[i // len(TOPICS) % 3]

    def take(table, n):
        return r.sample(table[int(novel)].split(), n)

    person, a, b = take(CAST, 3)
    item, other = take(OBJECT, 2)
    pool = {"comfort": HOBBY, "flavor": MEAL, "effort": HOBBY, "place": PLACE}
    vals = (a, b) if kind == "listener" else tuple(take(pool[kind], 2))
    days = sorted(r.sample(range(1, 29), 4))
    month = r.randint(1, 12)
    q = ask(kind, person, item, novel)
    variants = []
    permutation = r.sample(range(3), 3)
    # A single changed observation can fall in any of the first three slots.
    # Both alternatives are present in every informative observation.
    for arm in (0, 1):
        if mode == "binding":
            wins = tuple((arm, 0, 1)[n] for n in permutation)
        elif mode == "retention":
            wins = (arm, arm, None)
        else:
            wins = (0, 0, 0)
        s = []
        events = []
        for j, win in enumerate((*wins, None)):
            day = days[0] if mode == "spacing" and arm and j < 3 else days[j]
            s.append(Visit(day, vals, win))
            if win is None:
                msg = (f"说好下次再聊，{other}先放在桌边。", f"{other}收好了，还没开始新的尝试。")[j % 2]
            else:
                msg = describe(kind, person, item, (vals[win], vals[1 - win]), novel)
            date = f"{month}月{day}日" if not novel else f"{month}月的{day}号"
            events.append(date + "，" + msg)
        variants.append(Encounter(tuple(events), q, repeated(s), mode + "_" + kind))
    if r.choice((True, False)):
        variants.reverse()
    if variants[0].answer == variants[1].answer or variants[0].events[-1] != variants[1].events[-1]:
        raise ValueError("invalid contrast")
    return tuple(variants)
