"""Event cues and decaying fast weights. Source text always comes from a stored episode."""

import math
import re
from datetime import date

import torch

MEAL = {
    "早餐": r"早餐|早饭|早上|清晨",
    "午餐": r"中午|午饭|午餐|晌午",
    "晚餐": r"晚饭|晚餐|晚上|夜里|晚间",
}
FOOD = re.compile("吃|早餐|午餐|晚餐|早饭|午饭|晚饭|用餐|点了")
SALIENCE = re.compile(
    "难忘|至今|第一次|永远|非常重要|强烈|崩溃|吵架|争吵|大吵|决裂|争执|冲突|失去|分手|受伤|获奖|结婚|毕业|录取"
)
CUE = re.compile("线索|提示|想起来|当时|那天|那次|记起来|再想想|仔细想|好好想")


def meal(s):
    if not FOOD.search(s):
        return ""
    return next((title for title, expr in MEAL.items() if re.search(expr, s)), "用餐")


def strength(gist, days, interference=0):
    half = 75 if SALIENCE.search(gist) else 6
    return 2 ** (-max(0, days) / half) / (1 + 0.025 * interference)


def triggers(q, day):
    return bool(
        (meal(q) or SALIENCE.search(q))
        and (day or re.search("那次|哪天|之前|最近|还记得|上次|线索|那天", q))
        and re.search("什么|啥|谁|哪|记得|吗|[?？]|回忆|想想|线索", q)
        and not re.search(
            "建议|怎么做|吃什么好|该吃|想吃|准备|应该|要不要|如何|打算|你想|你吃|可以吃|推荐|我能吃", q
        )
    )


class CueIndex:
    """Single-pass updates of normalized associative rows, separate from the base LoRA."""

    def __init__(self, features, grams):
        self.features = features
        self.grams = grams
        self.reset()

    def reset(self):
        self.rows = {}
        self.groups = {}
        self.postings = {}
        self.weights = None

    def sync(self, episodes):
        # Rebuild on deletion, append on ordinary writes. Expire old in-memory rows on forget.
        if len(self.rows) == len(episodes) and all(e.patch_id in self.rows for e in episodes):
            return
        if not self.rows.keys() <= set(e.patch_id for e in episodes):
            self.reset()
        fresh = [e for e in episodes if e.patch_id not in self.rows]
        if not fresh:
            return
        x = self.features([e.gist for e in fresh])
        self.weights = x if self.weights is None else torch.cat([self.weights, x])
        for e in fresh:
            i = len(self.rows)
            self.rows[e.patch_id] = i
            for g in self.grams(e.gist):
                self.postings.setdefault(g, set()).add(i)
            key = meal(e.gist)
            for cue in filter(
                None,
                [
                    key,
                    "用餐" if key and key != "用餐" else "",
                    "强印象" if SALIENCE.search(e.gist) else "",
                ],
            ):
                self.groups.setdefault(cue, []).append(i)

    def query(self, q, episodes, today, day):
        self.sync(episodes)
        slot = meal(q) or "强印象"
        candidates = self.groups.get(slot, [])
        salient = set(self.grams(q))
        for w in (
            "之前吃了什么",
            "午餐午饭中午",
            "晚餐晚饭晚上",
            "早餐早饭早上",
            "我还记得",
            "线索是",
            "那天那次",
            "我昨天",
            "吃的啥",
            "我去哪里",
            "到底吃了什么",
        ):
            salient.difference_update(self.grams(w))
        if not candidates:
            return [], False
        extra = q.partition("线索是")[2].strip(" ？?。")
        extra = re.sub(r"^(?:线索是|线索|提示|我记得|好像|似乎|当时|那天|是在|在|[:：，, ])+", "", extra)
        if re.match("查记录|查档|再想想", extra):
            extra = ""
        import collections

        query = self.features([q])[0]
        support = collections.Counter()
        for g in salient:
            indices = self.postings.get(g, ())
            for i in indices:
                support[i] += math.log((len(episodes) + 1) / (len(indices) + 1))
        place = re.search(
            r"(?:在|去)([^，,。！？?]{2,14}?)(?:店|餐馆|饭馆|餐厅|食堂|街|路|园|馆|楼)(?=吃|早|中|午|晚|点|的|用|[，,？?]|$)",
            q,
        )
        place_name = place[0][1:] if place else ""
        codes = re.findall(r"\d{2,}", re.sub(r"\d+天前|\d{4}[-/年]\d+[-/月]\d+日?", "", q))
        hits = []
        for pos, i in enumerate(candidates):
            e = episodes[i]
            d = date.fromisoformat(e.time_ref)
            if day and d != day or d > today:
                continue
            if codes and any(x not in e.gist for x in codes):
                continue
            if place_name and place_name not in e.gist:
                continue
            if (
                extra
                and len(extra) >= 2
                and extra not in e.gist
                and len(self.grams(extra) & self.grams(e.gist)) < max(1, 0.65 * len(self.grams(extra)))
            ):
                continue
            age = (today - d).days
            factor = strength(e.gist, age, min(len(candidates) - pos - 1, age * 3))
            overlap = len(salient & self.grams(e.gist))
            score = factor * (1 + max(0, float(self.weights[i] @ query))) + support[i]
            hits.append((score, i, e, overlap, factor))
        if not hits:
            return [], False
        if not day and "上次" in q:
            last = max(e.time_ref for _, _, e, _, _ in hits)
            hits = [h for h in hits if h[2].time_ref == last]
        hits.sort(key=lambda h: h[:2], reverse=True)
        best = hits[0]
        # Uncued distant meals need extra evidence. Records remain accessible via the archive.
        if best[4] < 0.20 and not best[3] and not re.search("查记录|查档|查一下记录", q):
            return [], True
        chosen = [
            h for h in hits if h[2].time_ref == best[2].time_ref and (not best[3] or h[3] == best[3])
        ]
        return [h[2] for h in chosen[:3]], False
