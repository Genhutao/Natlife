"""Recall candidates for the local profile. Only user episodes can back an idle association."""

import math
import re
from dataclasses import dataclass
from datetime import date

from .life_memory import ASK, DAY, SENSITIVE, day_for, grams
from .preferences import preference
from .recall_cues import SALIENCE, meal, strength

ASK_REVIEW = re.compile(
    r"(?:你)?(?:刚才|刚刚|上次|刚刚空闲时|空闲时|刚才空闲时)(?:你)?(?:联想到|想起|回顾|回想起|想)(?:了|的)?(?:哪件事|什么|啥)(?:了|呢|呀)?[？?。]*"
)
GENERIC = re.compile(
    "刚才|那天|这次|上次|记起来|还记得|刚刚|以前|想起|想想|最近|现在|后来|当时|中午|晚上|上午|下午|喜欢|不喜欢|讨厌|我在|去了|吃了|看到|想到|提到|感觉|觉得|还是|又在|真的|非常|有点|知道|原来|一起|自己|怎么|今天|昨天|真的|之前|什么|怎么样|时候|一个|已经|这个|那个|事情|朋友|同事|好像|突然|没有|起来|回来|原本|结果|这里|那里|刚好|线索|好久|一直|好像"
)
STOP = frozenset(
    (
        "到了",
        "的是",
        "说过",
        "我的",
        "新的",
        "一点",
        "都有",
        "那个",
        "真的",
        "好想",
        "又去",
        "打算",
        "但是",
        "不过",
        "开始",
        "一下",
        "好看",
        "好吃",
        "有些",
        "需要",
        "好像",
    )
)


def anchors(text):
    # Never create cues across punctuation, dates or discarded words.
    parts = re.split(r"[\W_]+", GENERIC.sub(" ", DAY.sub(" ", text.lower())))
    return {x for part in parts for x in grams(part) if x not in STOP and not x.isdigit()}


PLACE = re.compile(
    r"(?:在|去了?|到达|路过|经过|回到|离开)([一-龥A-Za-z0-9]{1,12}?(?:书店|餐厅|公园|商场|车站|大学|学校|食堂|超市|医院|博物馆|图书馆|电影院|咖啡馆|剧院|酒店))"
)


@dataclass(frozen=True)
class Link:
    seed: str
    source: str
    day: str
    cue: str
    conflict: bool

    def describe(self, memory):
        row = memory.mem.store.get(self.source)
        if (
            not row
            or row.type != "episode"
            or row.scope != "web"
            or row.status != "active"
            or row.metadata.get("source") != "user"
        ):
            return ""
        tag = "两次偏好表述不同，待确认" if self.conflict else "可能相关，未核实关系"
        return f"本轮「{self.seed[:48]}」 · 线索「{self.cue}」 · 用户记录 {self.day} #{self.source[-8:]}「{row.gist[:76]}」 · {tag}。"


def associate(seed, memory, *, today=None, recent=()):
    """Exact cue overlap first, then temporal salience. Abstain on a tied, ambiguous match."""
    today = today or date.today()
    if (
        not seed
        or SENSITIVE.search(seed)
        or re.search("假如|如果|假设|扮演|举例|翻译|造句|他说|她说|朋友说|小说里", seed)
    ):
        return
    keys = anchors(seed)
    if not keys:
        return
    when = day_for(seed, today)
    if DAY.search(seed) and not when:
        return
    # A dated question constrains recall. A new report can evoke an older day.
    if not ASK.search(seed):
        when = None
    places = set(PLACE.findall(seed))
    required = (
        set(
            re.findall(
                r"买了|借了|还了|送了|吃了|读了|看了|画了|丢了|写了|放在|遇到|看见|争吵|吵架", seed
            )
        )
        if ASK.search(seed)
        else set()
    )
    slot = meal(seed)
    pref = preference(DAY.sub("", seed))
    episodes = memory.rows("episode")
    index = memory.cues
    index.sync(episodes)
    hits = {}
    for key in sorted(keys):
        positions = index.postings.get(key, ())
        for pos in positions:
            hits[pos] = hits.get(pos, 0) + 1 + math.log((1 + len(episodes)) / (1 + len(positions)))
    ranked = []
    for pos, weight in hits.items():
        e = episodes[pos]
        if e.metadata.get("source") != "user" or SENSITIVE.search(e.gist):
            continue
        day = date.fromisoformat(e.time_ref)
        if (
            day > today
            or (when and day != when)
            or (slot and meal(e.gist) not in (slot, "用餐") and slot != "用餐")
        ):
            continue
        if e.gist.rstrip("。！") == DAY.sub("", seed).strip(" ，,。！"):
            continue
        if places and not any(place in e.gist for place in places):
            continue
        if required and not any(x in e.gist for x in required):
            continue
        other = preference(e.gist)
        conflict = bool(pref and other and pref[0] == other[0] and pref[1] != other[1])
        if pref and other and pref[0] != other[0]:
            continue
        shared = {k for k in keys & anchors(e.gist) if k in seed.lower() and k in e.gist.lower()}
        if not shared:
            continue
        if not conflict and len(shared) < 2 and len(shared) / len(keys) < 0.5:
            continue
        age = (today - day).days
        gain = strength(e.gist, age, min(len(episodes) - 1 - pos, age * 3))
        if not conflict and gain < 0.2 and len(shared) < 2:
            continue
        if e.patch_id in recent:
            continue
        cue = min(shared, key=lambda k: (len(index.postings[k]), seed.lower().find(k), k))
        cue = next((pl for pl in sorted(places) if pl in e.gist), cue)
        if pref and other:
            cue = pref[0]
        score = weight * (0.32 + gain) * (1.25 if SALIENCE.search(e.gist) else 1.0)
        ranked.append((conflict, score, pos, Link(seed, e.patch_id, e.time_ref, cue, conflict)))
    ranked.sort(reverse=True)
    if not ranked:
        return
    if not ranked[0][0] and len(ranked) > 1 and ranked[0][1] < 1.05 * ranked[1][1]:
        return
    return ranked[0][-1]
