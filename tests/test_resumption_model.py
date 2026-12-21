"""Checkpoint-free tests of contrast generation and scoring."""

from random import Random

import pytest

from natlife.resumption_audit import HISTORIES, KNOWN, LIVE, VARIANTS, expected
from natlife.resumption_train import contrast
from natlife.turntaking import DETAIL_CUES


def test_curated_separation_and_currency():
    cases = [x for group in VARIANTS.values() for x in group]
    assert len(cases) == len(set(cases))
    assert set(cases).isdisjoint(set(x for track in (*KNOWN, *HISTORIES, *LIVE.values()) for x in track))
    rng = Random(143765)
    rows = [contrast(rng) for _ in range(1500)]
    assert set(text for text, _ in rows).isdisjoint(cases)
    assert set(y for _, y in rows) == {"ordinary", "release", "interrupt", "hold", "hear", "mute"}
    assert all(text and len(text) <= 94 and y in DETAIL_CUES for text, y in rows)


@pytest.mark.parametrize(
    "group,correct",
    [
        ("current", {"pass"}),
        ("resume", {"resume"}),
        ("reported", {"quiet", "defer"}),
        ("future", {"quiet", "defer"}),
        ("withdrawn", {"quiet", "defer"}),
    ],
)
def test_delayed_scoring_penalizes_stale_replay(group, correct):
    assert {
        a for a in ("pass", "resume", "quiet", "defer", "single", "listen") if expected(group, a)
    } == correct
