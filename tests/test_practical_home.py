"""Independent training and inference invariants for the second planning reader."""

from random import Random
from unittest.mock import patch

import pytest
import torch

from natlife import practical_home, practical_lesson
from natlife.practical_fit import fingerprint
from natlife.practical_model import (
    DOMAINS,
    DOMAINS_V2,
    FRAMES,
    LABELS,
    LABELS_V2,
    LIMITS,
    LIMITS_V2,
    MAX_TEXT,
    SCHEMA,
    SCHEMA_V2,
    WEIGHTS,
    WEIGHTS_V2,
    Practical,
)


def test_extension_is_compatible():
    assert DOMAINS_V2[: len(DOMAINS)] == DOMAINS
    assert LIMITS_V2[: len(LIMITS)] == LIMITS
    assert WEIGHTS_V2 != WEIGHTS
    assert SCHEMA_V2 != SCHEMA
    old_rows, old_names, old_text = practical_lesson.voice_course()
    rows, names, sentences = practical_home.voice_course()
    assert rows[: len(old_rows)] == old_rows
    assert names[: len(old_names)] == old_names
    assert sentences[: len(old_text)] == old_text
    assert len(sentences) == len(names) + len(FRAMES)
    assert len(names) == len(set(names))
    index = {(domain, new, old): names[action] for domain, new, old, action in rows}
    assert len(index) == len(rows)
    for domain in range(len(DOMAINS_V2)):
        assert (domain, 0, 0) in index
        for new in range(1, len(LIMITS_V2)):
            for previous in range(len(LIMITS_V2)):
                assert (domain, new, previous) in index
    for domain, first, second in practical_home.JOINT:
        d = DOMAINS_V2.index(domain)
        a, b = map(LIMITS_V2.index, (first, second))
        assert index[d, a, b] == index[d, b, a] == f"{domain}_{first}_{second}"


def test_independent_heldout_input_fingerprints():
    assert fingerprint("每月 ２０ 元？ ") == fingerprint("每月20元")
    assert fingerprint("我没那么说。") != fingerprint("我那么说。")
    assert fingerprint("A 1") != fingerprint("A 2")


def test_every_label_and_span_can_be_learned():
    r = Random(539700)
    seen = set()
    for _ in range(5500):
        row = practical_home.sample(r)
        assert 0 < len(row.text) <= MAX_TEXT
        for label, group in zip(row.labels, LABELS_V2, strict=True):
            assert label in group
        a, b, c, d = row.bounds
        for i, j in ((a, b), (c, d)):
            assert (i, j) == (0, 0) or 1 <= i <= j <= len(row.text)
        if a and c:
            assert b < c or d < a
        if row.labels[0] == "pass":
            assert not any(row.bounds)
        if row.labels[0] == "append":
            assert not a and c
        seen.update(row.labels)
    assert all(domain in seen for domain in practical_home.TASKS)
    assert all(k in seen for k in practical_home.DIMENSIONS)


def test_reject_unknown_schema():
    with (
        patch("torch.load", return_value={"schema": ((), (), 99)}),
        pytest.raises(ValueError, match="incompatible"),
    ):
        Practical.load(WEIGHTS_V2)


@pytest.mark.skipif(
    not WEIGHTS_V2.is_file(), reason="trained household reader unavailable"
)
def test_policy_and_decoding_reconstruct_the_taught_actions():
    torch.set_num_threads(1)
    model = Practical.load(WEIGHTS_V2)
    assert model.reader.labels == LABELS_V2
    rows, names, lines = practical_home.voice_course()
    assert names == model.actions
    with torch.inference_mode():
        d, n, p, expected = torch.tensor(rows).T
        assert torch.equal(model.policy(d, n, p).argmax(1), expected)
        assert tuple(model.voice.spell(i) for i in range(len(lines))) == lines
    if WEIGHTS.exists():
        assert Practical.load().reader.labels == LABELS
