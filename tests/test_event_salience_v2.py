"""Independent checks for the v2 curriculum, reader and held-out transformations."""

import pytest
import torch

from natlife.event_salience import EventNet, EventSelector
from natlife.event_salience_dev import DEV, development_text
from natlife.event_salience_eval_v2 import BLIND, BLIND_SEED, changed
from natlife.event_salience_train import TRAIN_SEED as TRAIN_FIRST
from natlife.event_salience_train_v2 import OPTIONS, TRAIN_SEED
from natlife.event_salience_v2 import EventSelectorV2, contextual_links
from natlife.synthetic_long import build


def test_distinct_seeds_and_question_wordings():
    assert BLIND_SEED not in {TRAIN_FIRST, TRAIN_FIRST + 1, TRAIN_SEED, TRAIN_SEED + 1, 680099}
    # Test the data pipeline with artificial development scenes only.
    for serial in range(0, 25, 5):
        scene = build(serial, 660193)
        lines = scene["lines"]
        qs = [q["q"] for q in scene["questions"]]
        _, dev = development_text(lines, qs)
        edited, blind = changed("both")(lines, qs)
        assert len(edited) == len(lines)
        assert all(len({a, b, c}) == 3 for a, b, c in zip(qs, dev, blind, strict=True))
        assert changed("events")(lines, qs) == (edited, qs)
        assert changed("questions")(lines, qs) == (lines, blind)
        for row in scene["questions"]:
            assert any(row["expected"] in edited[i] for i in row["sources"])
    for phrase in BLIND.keys() & DEV.keys():
        assert BLIND[phrase] != DEV[phrase]
    for phrase in BLIND.keys() & OPTIONS.keys():
        assert BLIND[phrase] not in OPTIONS[phrase].split("|")


def test_anchor_requires_distinct_contexts():
    rows = ["红色手帕放在甲", "红色手帕放在乙", "白纸收进书橱"]
    features = contextual_links(rows, ["红色手帕呢？"], {})
    assert all(f[0] == 0 for f in features)
    features = contextual_links([*rows, "他把红色手帕送走了"], ["红色手帕呢？", "后来呢？"], {})
    assert [f[2] for f in features] == [1.0, 1.0, 0.0, 1.0]


def test_single_uncertain_candidate_and_abstention():
    selector = EventSelectorV2(EventNet(), {}, threshold=0.20)
    assert selector._choose((1, 3), [0.0, 0.001], 5) == []
    assert selector._choose((1, 3), [0.003, 0.005], 5) == [3]
    assert selector._choose((1, 3), [0.7, 0.9], 5) == [1, 3]
    assert selector._choose((1, 3), [0.7, 0.9], 0) == []


def test_cross_version_load_fails_closed(tmp_path):
    path = tmp_path / "format.pt"
    torch.save({"format": 1}, path)
    with pytest.raises(ValueError, match="format"):
        EventSelectorV2.load(path)
    torch.save({"format": 2}, path)
    with pytest.raises(ValueError, match="format"):
        EventSelector.load(path)
