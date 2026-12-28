"""Paper-inspired phasing must preserve every batch and deterministic provenance."""
from types import SimpleNamespace

import pytest

from natlife.sleep_course import build, cycles


def batches(kind, n):
    return [SimpleNamespace(kind=kind, number=i) for i in range(n)]


def test_wake_sleep_alternates_and_preserves_proportional_replay():
    new, replay = batches("code", 50), batches("language", 143)
    ordered = cycles(new, replay, wake=24)
    assert len(ordered) == len(new) + len(replay)
    assert ordered[:24] == new[:24]
    assert ordered[24:71] == replay[:47]
    assert ordered[71:95] == new[24:48]
    assert ordered[-48:] == replay[-48:]
    assert ordered[-1] is replay[-1]
    assert {id(x) for x in ordered} == {id(x) for x in new + replay}


def test_empty_new_or_replay_is_lossless():
    replay = batches("weights", 3)
    new = batches("code", 4)
    assert cycles([], replay) == replay
    assert cycles(new, []) == new
    with pytest.raises(ValueError):
        cycles(new, replay, wake=0)


def test_build_is_deterministic_and_does_not_mutate_batches():
    source = batches("language", 13) + batches("code", 5)
    before = [(b.kind, b.number) for b in source]
    first, info = build(source, wake=3, seed=991)
    second, same = build(source, wake=3, seed=991)
    assert info == same and first == second
    assert info["order"] == "wake_then_sleep"
    assert info["new_steps"] == 5 and info["replay_steps"] == 13 and info["cycles"] == 2
    assert [(b.kind, b.number) for b in source] == before


def test_generic_build_does_not_assume_public_tokenizer():
    source = batches("link", 2) + batches("code", 2)
    ordered, info = build(source, wake=1, seed=2)
    assert [b.kind for b in ordered] == ["code", "link", "code", "link"]
    assert info["new_steps"] == 2 and info["replay_steps"] == 2
