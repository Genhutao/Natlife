"""Independent deterministic invariants. No checkpoints or browser needed."""

import json
from dataclasses import replace
from random import Random
from types import SimpleNamespace

import pytest
import torch

from natlife.binding import Binding, Witness, active, presentations, restore_rows
from natlife.cue_archive import Trace
from natlife.cue_distill import check, extract, form_task
from natlife.durability import Durability
from natlife.experience_state import dump_experience, load_experience
from natlife.growth_memory import Experience, codes
from natlife.spoken_cues import realize, split


def row():
    return Binding(
        codes("和风"),
        4,
        torch.eye(8, 64) / 3,
        (Witness(1, 1, 0.6), Witness(5, 2, 0.6), Witness(11, 3, 0.7)),
        False,
        3,
    )


def test_compatibility():
    old = dump_experience(Experience())
    assert "bindings" not in old
    assert load_experience(old) == Experience()
    m = Experience(bindings=(row(),), clock=3)
    saved = dump_experience(m)
    assert set(saved["bindings"][0]) == {"matrix", "relation", "key", "witnesses", "corrected", "stamp"}
    original = load_experience(saved).bindings[0]
    torch.testing.assert_close(original.matrix, m.bindings[0].matrix)
    assert original.witnesses == row().witnesses
    assert original.key == row().key


@pytest.mark.parametrize(
    "key,bad",
    [
        ("matrix", torch.zeros(8, 64)),
        ("matrix", torch.full((8, 64), float("nan"))),
        ("matrix", torch.ones(8, 6)),
        ("stamp", 4),
        ("key", (0,)),
        ("relation", 1),
        ("witnesses", [(1, 1, 0.5)] * 3),
    ],
)
def test_malformed(key, bad):
    data = row().to_dict()
    data[key] = bad
    with pytest.raises(ValueError):
        restore_rows([data], 3)


def test_stream_preserves_corrections():
    def entry(d, t, v="淡红"):
        return Trace(codes("山石"), codes(v), 5, d, 0.55, t)

    history = Experience(
        archive=(entry(1, 1), entry(1, 2), entry(2, 3), entry(3, 4, "深蓝"), entry(4, 5))
    )
    support, changed = presentations(history, entry(5, 6))
    assert changed and tuple(w.turn for w in support) == (5, 6)
    s, _ = presentations(replace(history, archive=history.archive[:3]), entry(3, 4))
    assert tuple(w.turn for w in s) == (1, 3, 4)
    assert len(presentations(history, entry(60, 6))[0]) == 1


def test_no_spurious_activation():
    graph = SimpleNamespace()
    state = Experience(bindings=(row(),), clock=3)
    assert active(graph, state, codes("紫石"), 11, "") == ((), {})
    assert active(graph, state, row().key, 11, "weight") == ((), {})


def test_monotone_unrehearsed():
    net = Durability().eval()
    h = torch.randn(41, 6)
    age = torch.rand(41) * 120
    noise = torch.rand(41) * 500
    a = net(h, age, noise)
    assert (net(h, age + 21, noise) <= a).all()
    assert (net(h, age, noise + 50) <= a).all()


def test_unseen_surface_partitions():
    rows = [(str(i), "where", f"甲在什么地方呢{i}？") for i in range(100)]
    rows.extend([("1", "trait", "甲是乙。"), ("2", "type", "甲是乙？")])
    out = split(rows + rows)
    assert sum(map(len, out.values())) == 100 and out["holdout"]
    assert not set(map(tuple, out["holdout"])) & set(map(tuple, out["train"]))
    text, label, spans, _ = realize(Random(22), ("carrier", "是乙帮我保管着甲呢。"))
    assert label == "carrier" and spans[1][0] < spans[0][0] and "甲" not in text


def test_clue_verification():
    t = next(form_task(i) for i in range(14) if form_task(i).family == "trait")
    samples = ["甲长着乙。", "甲有个特点是乙。", "甲的特征是乙。", "甲不晓得。", "甲长着乙！"]
    assert extract(t, json.dumps(samples)) == samples[:3]
    assert check(replace(t, family="1,-1,0"), "[0,1,2]") == {"1": "container", "0": "carrier"}
    with pytest.raises(ValueError):
        check(replace(t, family="0,1"), "[true,2]")
