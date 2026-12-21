"""Data and reader training checks that do not require local model checkpoints."""

from random import Random

import torch

from natlife.growth_language import EDGES, LABELS, WIDTH
from natlife.sprout_lessons import sample
from natlife.sprout_train import prepare
from natlife.timeline import decode, symbols


def test_sprout_cover_and_mentions():
    a, b = Random(417), Random(417)
    seen = set()
    orders = set()
    for _ in range(2400):
        row = sample(a)
        assert row == sample(b)
        text, act, bounds, important = row
        assert 0 < len(tuple(symbols(text))) <= 94
        assert not important or act in EDGES
        seen.add(act)
        first, second = bounds
        assert bool(first) == (act != "plain")
        assert bool(second) == (act in EDGES)
        for span in bounds:
            if span:
                left, right = span
                assert 0 <= left < right <= len(text)
                assert len(tuple(symbols(text[left:right]))) <= WIDTH
        if second:
            orders.add(first[0] < second[0])
            assert first[1] <= second[0] or second[1] <= first[0]
            assert text[slice(*first)] != text[slice(*second)]
    assert seen == set(LABELS)
    assert orders == {True, False}


def test_sprout_character_boundaries_and_reversal():
    rows = [
        ("🌸「红舟」里放着📕。", "container", [(8, 9), (2, 4)], True),
        ("那怎么办", "plain", [(), ()], False),
    ]
    ids, lens, labels, mask, important = prepare(rows)
    assert [decode(ids[0][tags.bool()].tolist()) for tags in mask[0].T] == ["📕", "红舟"]
    assert not mask[1].any()
    assert not mask[0, int(lens[0]) - 1].any()
    assert labels.tolist() == [LABELS.index("container"), LABELS.index("plain")]
    assert important.tolist() == [1.0, 0.0]
    assert torch.equal(ids[1, lens[1] :], torch.zeros_like(ids[1, lens[1] :]))


def test_expanded_stream_reference_and_scope():
    from natlife.sprout_reference import ANAPHORA, RELATIVE
    from natlife.sprout_wide import sample as expanded

    a = Random(91744)
    ordinary = set()
    pronouns = set()
    relatives = set()
    for _ in range(3600):
        text, act, bounds, _ = expanded(a)
        assert len(tuple(symbols(text))) <= 94
        assert ".t" not in text and ".r" not in text
        x, y = bounds
        assert bool(y) == (act in EDGES)
        if act == "plain":
            assert not x
            continue
        name = text[slice(*x)]
        assert 0 < len(tuple(symbols(name))) <= WIDTH
        if y:
            value = text[slice(*y)]
            assert 0 < len(tuple(symbols(value))) <= WIDTH
            assert value != name
        if name in ANAPHORA:
            pronouns.add(act)
        elif name in RELATIVE:
            relatives.add(act)
        else:
            ordinary.add(act)
    assert ordinary == set(LABELS) - {"plain"}
    for referents in (pronouns, relatives):
        assert {"type", "trait", "where", "property", "purpose"} <= referents
