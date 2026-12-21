"""Independent checks for synthetic floor-control supervision."""

import re
import unicodedata
from collections import Counter
from random import Random

import pytest

from natlife.floor_variation import draw
from natlife.turntaking_phrases import examples

LABELS = {"ordinary", "mute", "hold", "release", "ack", "limit", "interrupt"}


def _normalize(text):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())


@pytest.fixture(scope="module")
def sample():
    rng = Random(1104)
    return [draw(rng) for _ in range(30_000)]


def test_seed_controls_both_class_and_surface_form(sample):
    rng = Random(1104)
    other = Random(999)
    assert [draw(rng) for _ in range(100)] == sample[:100]
    assert [draw(other) for _ in range(100)] != sample[:100]


def test_unique_balanced_and_bounded(sample):
    frequencies = Counter(label for _, label in sample)
    assert set(frequencies) == LABELS
    assert all(3800 < n < 4800 for n in frequencies.values())
    assert all(text and text == text.strip() and len(text) <= 65 for text, _ in sample)
    assert len({_normalize(text) for text, _ in sample}) >= 22_000


def test_no_identical_reference_phrasing(sample):
    # The comparison is evaluation-only. The training generator does not read test inputs.
    candidates = {_normalize(text) for text, _ in sample}
    overlap = not candidates.isdisjoint(_normalize(text) for text, _ in examples(heldout=True))
    assert not overlap


def test_short_medium_and_long_in_every_class(sample):
    means = []
    for category in LABELS:
        lengths = [len(text) for text, label in sample if label == category]
        assert sum(n < 15 for n in lengths) > 120
        assert sum(15 <= n <= 38 for n in lengths) > len(lengths) // 2
        assert sum(n > 38 for n in lengths) > 35
        means.append(sum(lengths) / len(lengths))
    assert max(means) - min(means) < 6
    assert sum(15 <= len(text) <= 38 for text, _ in sample) > 19_000


def test_quotation_marks_do_not_identify_a_unique_class(sample):
    assert {label for text, label in sample if "“" in text and "”" in text} == LABELS
    assert {label for text, label in sample if "“" not in text and "”" not in text} == LABELS
