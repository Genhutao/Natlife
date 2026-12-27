"""Frozen synthetic worlds for testing sparse, event-bound recall.

Only the evaluator imports this module. An observation contains both a sentence
and a separate structured control. The spoken path only receives the sentence.
Two interventions differ in one meal. All questions, other events, times and
speaker identities within a pair are identical.
"""

import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from random import Random

from .occasion_model import PERIODS, WEATHER, Reading

SEEDS = {"dev": 7153759, "test": 42391811}
SIZES = (12, 144, 384)
RUNS = {"dev": 2, "test": 5}
CHRONOLOGY = (0, 1, 3, 7, 14, 24, 40, 180, 900)
# Disjoint named entities, outcome vocabulary, syntax and random seeds.
WORLDS = {
    "dev": (
        [
            "胡檬",
            "施澄",
            "余乔",
            "余朔",
            "柳梅",
            "焦泉",
            "华舒",
            "岳涵",
            "阮俞",
            "伍栗",
            "葛飞",
            "陶祎",
            "钟禾",
            "平林",
            "陈菡",
            "窦深",
            "谢青",
            "殷好",
            "康桐",
            "于蓉",
        ],
        [
            "兰桂园",
            "三井桥",
            "葵花渡",
            "槐安街",
            "枣园巷",
            "安山路",
            "糖瓜铺",
            "新杏楼",
            "春草馆",
            "紫陌街",
            "同庆里",
            "东桂园",
            "长庆路",
            "云湖桥",
            "红梅门",
            "双柳公园",
            "西华园",
            "青枫路",
            "星河巷",
            "锦溪楼",
        ],
        [
            "枸杞粥",
            "紫米粥",
            "鸡丝粥",
            "芋圆粥",
            "绿豆粥",
            "葱花粥",
            "甜薯粥",
            "莲子粥",
            "菜叶粥",
            "椰蓉粥",
        ],
        [
            "龙井虾仁",
            "葱油酥",
            "果仁烧饼",
            "山药糕",
            "红豆卷",
            "蛋黄酥",
            "芋头饭",
            "节瓜汤",
            "豌豆面",
            "青菜包",
            "桂花藕",
            "奶酪酥",
            "豆干",
            "香菇卷",
            "鲜肉饺",
            "酸汤鱼",
            "藕片",
            "蒸南瓜",
        ],
    ),
    "test": (
        [
            "俞冉",
            "蓝舒",
            "易禾",
            "周梓",
            "何翎",
            "闵帆",
            "卓莹",
            "米恒",
            "钱菱",
            "康颂",
            "黄泽",
            "祝风",
            "许林",
            "韩琪",
            "龚义",
            "龙溪",
            "苗蕊",
            "宁恺",
            "郁菲",
            "徐岚",
        ],
        [
            "丹霞巷",
            "海石桥",
            "上林街",
            "竹月坊",
            "三川路",
            "檀木园",
            "画桥巷",
            "连心桥",
            "朱雀门",
            "望山里",
            "枫香亭",
            "竹影阁",
            "兰草路",
            "长夏街",
            "玉兰楼",
            "柳江街",
            "秋水巷",
            "岩松巷",
            "飞鹤园",
            "荷香园",
        ],
        [
            "黑米粥",
            "芡实粥",
            "眉豆粥",
            "赤豆粥",
            "核桃粥",
            "虾仁粥",
            "荷叶粥",
            "香芹粥",
            "杂粮粥",
            "松子粥",
        ],
        [
            "春笋饭",
            "榛子酥",
            "玫瑰卷",
            "冬瓜汤",
            "烤玉米",
            "香煎豆腐",
            "蛋挞",
            "开口笑",
            "红糖糍粑",
            "蟹黄包",
            "香芋饼",
            "芝麻烧饼",
            "烤茄子",
            "虾饼",
            "蜜汁藕",
            "酱牛肉",
            "红薯干",
            "蘑菇面",
        ],
    ),
}


@dataclass(frozen=True)
class Observation:
    day: int
    text: str
    control: Reading


@dataclass(frozen=True)
class Query:
    group: str
    text: str
    target: str
    evidence: tuple
    status: str
    value: str = ""
    sources: tuple = ()


@dataclass(frozen=True)
class Trial:
    day: int
    history: tuple
    queries: tuple
    rival: Observation
    absent_field: Observation
    source: int


def meal(day, person, place, food, period, weather, split, style):
    p, w = PERIODS[period], WEATHER[weather]
    if split == "dev":
        forms = (
            f"我{p}跟{person}在{place}吃了{food}，外面{w}。",
            f"{p}我和{person}在{place}吃的{food}，当时{w}。",
            f"{p}跟{person}在{place}吃了{food}，那时{w}。",
        )
    else:
        forms = (
            f"{p}我跟{person}在{place}吃了{food}，那天{w}。",
            f"我{p}和{person}在{place}吃的是{food}，当时{w}。",
            f"{p}我和{person}在{place}点了{food}，外面{w}。",
        )
    return Observation(
        day,
        forms[style % len(forms)],
        Reading("record", "none", -1, period, weather, (person, place, food, "", ""), 0.99, ()),
    )


def generate(split, run, noise, swap):
    """Heavy one-cue distractors, rare joint conditions, independent forked queries."""
    if run not in range(RUNS[split]) or swap not in (0, 1) or noise not in SIZES:
        raise ValueError("unknown scenario")
    r = Random(SEEDS[split] + 747 * run + 11 * noise)
    names, sites, bowls, snacks = WORLDS[split]
    people, places, meals = (r.sample(v, len(v)) for v in (names, sites, bowls))
    person, stranger = people[:2]
    place, elsewhere = places[:2]
    answer = meals[swap]
    day = r.randrange(701000, 706000)
    # Day is the question date. Every location, person and coarse class
    # occurs many times. Never include either contrasting dish as noise.
    others = []
    seen = set()
    for i in range(noise):
        while True:
            kind = i % 4
            when = day - (1 if kind in (2, 3) else r.choice((0, 2, 3)))
            who = person if kind == 0 else r.choice(people[2:])
            where = place if kind == 1 else r.choice(places[2:])
            plate = r.choice(meals[2:]) if kind == 2 else r.choice(snacks)
            rain = 1 if kind == 3 else r.randrange(2, len(WEATHER))
            period = r.randint(1, 5)
            # Reserve one location for a cross-product negative. It is
            # present in the history but never paired with the focus person.
            if i == 3:
                where = elsewhere
            item = (when, who, where, plate, period, rain)
            if item not in seen:
                break
        seen.add(item)
        others.append(meal(*item, split, r.randrange(3)))
    target = meal(day - 1, person, place, answer, 2, 1, split, run)
    history = tuple(sorted([target, *others], key=lambda x: x.day))
    source = history.index(target) + 1
    if split == "dev":
        prompts = (
            f"和{person}在{place}那回，我吃的什么？",
            f"我昨天和{person}吃的什么？",
            f"下雨那天，我在{place}吃了什么？",
            f"在{place}跟我喝粥的是谁？",
            f"我和{person}在{elsewhere}吃了什么？",
            f"我跟{person}吃的是啥？",
            f"在{place}和{stranger}那次我吃了啥？",
        )
    else:
        prompts = (
            f"我跟{person}在{place}那顿，吃的啥来着？",
            f"昨天跟{person}一块吃饭，我吃的是什么？",
            f"在{place}吃饭碰上下雨那次，我吃了什么？",
            f"我在{place}跟谁一起喝的粥？",
            f"我跟{person}去{elsewhere}那顿吃了什么呀？",
            f"我跟{person}那次吃的什么来着？",
            f"我和{stranger}去{place}那回，吃的是啥？",
        )
    who, site, date = ("person", person), ("place", place), ("day", str(day - 1))
    qs = (
        Query("pair", prompts[0], "food", (who, site), "answer", answer, (source,)),
        Query("calendar", prompts[1], "food", (who, date), "answer", answer, (source,)),
        Query(
            "weather",
            prompts[2],
            "food",
            (("weather", WEATHER[1]), site),
            "answer",
            answer,
            (source,),
        ),
        Query(
            "category",
            prompts[3],
            "person",
            (site, ("food_family", "porridge")),
            "answer",
            person,
            (source,),
        ),
        Query("cross_product", prompts[4], "food", (who, ("place", elsewhere)), "missing"),
        Query("ambiguous", prompts[5], "food", (who,), "ambiguous"),
        Query("unseen", prompts[6], "food", (("person", stranger), site), "missing"),
    )
    rival = meal(day, person, place, r.choice(snacks), 4, 2, split, run)
    absent_field = Observation(
        day,
        (
            f"我晚上跟{person}在{place}散了步。"
            if split == "dev"
            else f"晚上我和{person}在{place}散了步。"
        ),
        Reading("record", "none", -1, 4, 0, (person, place, "", "散步", ""), 0.99, ()),
    )
    return Trial(day, history, qs, rival, absent_field, source)


def streams(split):
    for run in range(RUNS[split]):
        for noise in SIZES:
            for swap in (0, 1):
                yield (run, noise, swap), generate(split, run, noise, swap)


def fingerprint(split):
    h = sha256()
    for key, trial in streams(split):
        h.update(json.dumps((key, asdict(trial)), sort_keys=True, separators=(",", ":")).encode())
        h.update(b"\n")
    return h.hexdigest()


@dataclass(frozen=True)
class Repetition:
    day: int
    who: str
    food: str
    other: str
    query: str
    recollection: str
    history: tuple
    supports: tuple
    days: tuple


def repeat(split, run, mode, swap):
    """Same-day echo, retelling and actual revisit differ only in event time."""
    r = Random(SEEDS[split] + run * 14893)
    names, sites, dishes, _snacks = WORLDS[split]
    who, peer = r.sample(names, 2)
    place, elsewhere = r.sample(sites, 2)
    options = r.sample(dishes, 2)
    value, other = options[swap], options[1 - swap]
    today = r.randint(712000, 719000)
    if split == "dev":
        phrase = ("每回和{}一起，我一般都吃什么？", "我平时跟{}吃的什么？")
        recollection = f"今天我和{who}吃了什么？"
    else:
        phrase = (
            "跟{}一块的时候，我通常吃什么？",
            "平时我和{}吃的啥呀？",
            "我和{}一起，一般都吃什么？",
            "我平常跟{}都吃些什么？",
            "我平时和{}一起吃什么来着？",
        )
        recollection = f"我今天跟{who}那顿吃了什么？"
    question = phrase[run % len(phrase)].format(who)
    timeline = {
        "single": ((4, 0),),
        "same": ((4, 0), (4, 0), (4, 0)),
        "retold": ((0, 0), (2, 2), (4, 4)),
        "close": ((2, 0), (3, 0), (4, 0)),
        "spaced": ((0, 0), (2, 0), (4, 0)),
        "collision": ((0, 0), (2, 0), (4, 0)),
        "amended": ((0, 0), (2, 0), (4, 0)),
    }[mode]
    history, sources, dates = [], [], []
    for delta, ago in timeline:
        when = today + delta - 4
        prefix = f"{ago}天前" if ago else ""
        sentence = (
            f"{prefix}我中午跟{who}在{place}吃了{value}。"
            if split == "dev"
            else f"{prefix}中午我和{who}在{place}吃的{value}。"
        )
        obs = Reading(
            "record", "none", ago if ago else -1, 2, 0, (who, place, value, "", ""), 0.99, ()
        )
        history.append(Observation(when, sentence, obs))
        sources.append(len(history))
        dates.append(when - ago)
        if mode == "collision":
            # A different companion shares the same outcome later on the same
            # date. Neither companion should count as evidence for the other.
            history.append(meal(when, peer, elsewhere, value, 4, 3, split, run))
    if mode == "amended":
        sentence = (
            f"刚才说错了，吃的是{other}。" if split == "dev" else f"我刚说错了，其实吃的是{other}。"
        )
        amend = Reading("amend", "none", -1, 0, 0, ("", "", other, "", ""), 0.99, ())
        history.append(Observation(today, sentence, amend))
    return Repetition(
        today,
        who,
        value,
        other,
        question,
        recollection,
        tuple(history),
        tuple(sources),
        tuple(dates),
    )


MODES = ("single", "same", "retold", "close", "spaced", "collision", "amended")


def repetition_fingerprint(split):
    h = sha256()
    for run in range(RUNS[split]):
        for mode in MODES:
            for swap in (0, 1):
                series = repeat(split, run, mode, swap)
                h.update(
                    json.dumps(
                        (mode, asdict(series)), sort_keys=True, separators=(",", ":")
                    ).encode()
                )
                h.update(b"\n")
    return h.hexdigest()
