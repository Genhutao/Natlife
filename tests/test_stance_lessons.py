from collections import Counter
from random import Random

from natlife.stance_lessons import (
    _EVENTS,
    _VOICES,
    INTENTS,
    MOODS,
    OWNERS,
    SEEDS,
    Stance,
    _attribute,
    sample,
)
from natlife.timeline import symbols


def test_authored_examples_and_event_pairs():
    assert len({row.text for row in SEEDS}) == len(SEEDS) >= 160
    for row in SEEDS:
        assert row.text.strip() == row.text and 0 < len(tuple(symbols(row.text))) <= 94
        assert row.mood in MOODS and row.intent in INTENTS and row.owner in OWNERS
        assert row.owner == "self" or row.mood == "neutral"
    assert set(_VOICES) == set(MOODS[1:])
    assert len(_EVENTS) >= 10
    for scene in _EVENTS:
        assert len(set(scene)) == len(MOODS)
        assert all(len(tuple(symbols(scene[0] + line))) <= 94 for line in scene[1:])


def test_same_words_with_different_speakers():
    rng = Random(2753)
    for mood, lines in _VOICES.items():
        for line in lines:
            assert _attribute(rng, line, "self") == line
            for owner in ("other", "fiction"):
                quoted = _attribute(rng, line, owner)
                assert quoted != line and line in quoted
            assert Stance(line, mood, "plain", "self") in SEEDS


def test_consistency_and_coverage():
    rng = Random(9375)
    other = Random(9375)
    assert [sample(rng) for _ in range(100)] == [sample(other) for _ in range(100)]
    observed = {}
    counts = Counter()
    moods = Counter()
    for _ in range(40000):
        row = sample(rng)
        assert isinstance(row, Stance)
        assert row.text.strip() and len(tuple(symbols(row.text))) <= 94
        assert row.mood in MOODS and row.intent in INTENTS and row.owner in OWNERS
        assert row.owner == "self" or row.mood == "neutral"
        assert observed.setdefault(row.text, row) == row
        counts[row.mood, row.intent] += 1
        moods[row.owner] += 1
    assert len(observed) >= 20000
    assert all(moods[k] > 1000 for k in OWNERS)
    assert all(counts[mood, intent] > 90 for mood in MOODS for intent in INTENTS)
