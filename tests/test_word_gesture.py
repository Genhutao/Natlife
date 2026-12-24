"""Event direction and explicit recall without renewing consent or evidence."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from natlife.joint_session import Notion
from natlife.word_gesture import Link
from natlife.word_gesture_fit import label
from natlife.word_gesture_session import Interaction, active, observed, propose, recent


def row(idx=2, move="act", kind="hug", speaker="actor", source=2, created=8):
    return Notion(idx, created, "cat", "talk", interaction=Interaction(kind, speaker, move, source))


def scene(cue, at=5):
    return SimpleNamespace(
        turn=at,
        active_role="cat",
        live_flow=None,
        _origin=lambda name: 1,
        system=SimpleNamespace(
            gesture=SimpleNamespace(
                net=SimpleNamespace(link=lambda t, c: cue),
                voice=SimpleNamespace(spell=lambda key: key[0]),
            ),
            acting=SimpleNamespace(
                policy=SimpleNamespace(choose=lambda x: SimpleNamespace(state=(0.2, 0.1, 0.6)))
            ),
        ),
    )


@pytest.mark.parametrize("who,new,move", [("user", "actor", "reverse"), ("actor", "actor", "same")])
def test_binding_depends_on_prior_participant(who, new, move):
    assert label("turn_actor", ("touch", who, "cat")) == (move, "touch", new)
    assert label("turn_actor", ("touch", who, "ordinary")) == ("other", "none", "none")
    assert label("turn_actor", ("none", "none", "cat")) == ("other", "none", "none")
    assert label("reverse", ("toy", "user", "cat")) == ("other", "none", "none")


def test_relative_moves_depend_on_the_original_evidence():
    first = row()
    change = row(3, "reverse", speaker="user")
    rec = row(4, "recall", speaker="user", source=3)
    rows = [first, change, rec]
    reply = propose(scene(Link("reverse", "hug", "actor", 1), 4), "", rows, 0, 14)
    assert reply.sources == (1, 2, 3, 4, 5)
    assert reply.text == "do_hug_actor"
    assert observed(reply.report()) == Interaction("hug", "actor", "reverse", 2)
    assert reply.report()["performed"] is False
    assert reply.report()["scene_only"] is True
    assert active(rows, 5, 14, 0) is change
    assert active(rows, 5, 14, 1) is None
    assert active(rows[1:], 5, 14, 0) is None
    assert active([replace(first, revoked=True), change, rec], 5, 14, 0) is None
    assert active(rows, 5, 158, 0) is None
    assert active(rows, 5, 7, 0) is None
    assert active([first, row(7, "same")], 8, 14, 0) is None


def test_recollecting_after_stop_does_not_resume():
    first = row()
    stop = row(3, "stop", kind="none", speaker="none", source=3)
    rec = row(4, "recall")
    rows = [first, stop, rec]
    assert recent(rows, 5, 20) == (first,)
    assert active(rows, 5, 20, 0) is None
    assert propose(scene(Link("reverse", "hug", "user", 1), 4), "", rows, 0, 20) is None
    assert observed({"intent": "recite"}) is None


def test_specific_cue_overrides_recency_and_cannot_refresh_itself():
    rows = [row(), row(3, "act", kind="touch", source=3), row(4, "recall"), row(5, "recall")]
    c = scene(Link("recall", "hug", "none", 1))
    p = propose(c, "", rows, 0, 30)
    assert p.text == "recall_hug_actor" and p.sources == (1, 2, 6)
    assert "affect_state" not in p.report()
    for t, stamp in [(5, 238), (11, 15)]:
        c.turn = t
        assert propose(c, "", rows, 0, stamp).text == "unknown"
    c.active_role = "none"
    assert propose(c, "", rows, 0, 10) is None


def test_mismatched_previous_event_never_supplies_a_new_act():
    for event in (
        Link("same", "touch", "actor", 1),
        Link("reverse", "hug", "actor", 1),
        Link("same", "hug", "user", 1),
    ):
        assert propose(scene(event, 2), "", [row()], 0, 18) is None
    assert recent([replace(row(), revoked=True)], 3, 12) == ()
