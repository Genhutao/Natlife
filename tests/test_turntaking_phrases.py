"""Check the two manual turn-taking partitions without loading a model."""

import re
import unicodedata
from collections import Counter

from natlife.turntaking_phrases import examples

LABELS = {"ordinary", "mute", "hold", "release", "ack", "limit", "interrupt"}


def normalized(text):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())


def test_balanced_complete_partitions():
    for heldout, minimum in ((False, 400), (True, 80)):
        rows = list(examples(heldout=heldout))
        counts = Counter(label for text, label in rows)
        assert len(rows) >= minimum
        assert set(counts) == LABELS
        assert max(counts.values()) - min(counts.values()) <= 1
        assert all(text and text == text.strip() and "\n" not in text for text, _ in rows)
        assert rows == list(examples(heldout=heldout))


def test_no_duplicate_inputs_in_either_partition_or_across_partitions():
    rows = list(examples()) + list(examples(heldout=True))
    counts = Counter(normalized(text) for text, _ in rows)
    assert "" not in counts
    assert {key: n for key, n in counts.items() if n > 1} == {}


def test_reporting_negation_and_instruction_changes():
    labels = dict(examples())
    assert labels["我没有叫你闭嘴啊"] == "ordinary"
    assert labels["小余说她讲完了"] == "ordinary"
    assert labels["连好的也别说"] == "mute"
    assert labels["你可以答，不过要等我写完"] == "hold"
    assert labels["刚才说先别回，现在可以回了"] == "release"
    assert labels["我只想让你听我说"] == "ack"
    assert labels["我没让你不回，我让你只回一行"] == "limit"
    assert labels["不用听我讲完了，先说说你是谁"] == "interrupt"
