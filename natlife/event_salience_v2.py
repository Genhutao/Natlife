"""Context-aware lexical features for the second, independently trained reader."""

from collections import Counter, defaultdict
from functools import lru_cache

from .event_salience import BUDGET, CHECKPOINT, EventSelector, _chunks, _links, _text


CHECKPOINT_V2 = CHECKPOINT.with_name("event_salience_v2.pt")


def contextual_links(lines, questions, common):
    """Discount repeated scaffolding; emphasize strings used in varied surroundings."""
    contexts = defaultdict(set)
    counts = Counter()
    asked = set()
    for q in questions:
        for n in (3, 4):
            asked.update(_chunks(_text(q), n))
    for s in lines:
        s = _text(s)
        for n in (2, 3, 4):
            for i in range(len(s) - n + 1):
                left = s[i - 1] if i else ""
                right = s[i + n:i + n + 1]
                contexts[s[i:i + n]].add((left, right))
                counts[s[i:i + n]] += 1
    local = {
        g: common.get(g, 1.0) * (0.1 if counts[g] > 1 and len(v) == 1 else 1.0)
        for g, v in contexts.items()
    }
    # Reuse two count slots for global and per-line indicators. A repeated phrase
    # in multiple contexts can ground a follow-up even after rewording the question.
    anchors = {g for g in asked if len(contexts.get(g, ())) > 1}
    features = _links(lines, questions, local)
    for s, f in zip(lines, features, strict=True):
        f[0] = float(bool(anchors))
        f[2] = float(any(g in _text(s) for g in anchors))
    return features


class EventSelectorV2(EventSelector):
    format_version = 2

    @classmethod
    def load(cls, path=CHECKPOINT_V2):
        return super().load(path)

    def _features(self, lines, questions):
        return contextual_links(lines, questions, self.common)

    def _choose(self, indices, p, budget):
        selected = super()._choose(indices, p, budget)
        if not selected and budget and p and max(p) >= 0.002:
            # Keep one weak candidate in the uncertainty band. Scores below
            # the lower bound still produce an empty result.
            return [indices[p.index(max(p))]]
        return selected


@lru_cache(maxsize=1)
def _default():
    return EventSelectorV2.load()


def select(lines, questions, *, budget=BUDGET):
    return _default().select(lines, questions, budget=budget)
