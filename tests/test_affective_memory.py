"""Local tests of event/response grounding. No checkpoints required for the unit cases."""

from random import Random

import pytest
import torch

from natlife.affective_data import sample, transition
from natlife.affective_memory import (
    ACTS,
    FEELINGS,
    MODES,
    AffectDecision,
    AffectiveMemory,
    N,
)
from natlife.affective_train import loss, make
from natlife.affective_voice import VARIANTS
from natlife.affective_voice_train import targets


def test_frame_domain_unique_and_finite():
    pairs = list(targets())
    frames = {tuple(x) for x, _ in pairs}
    assert len(frames) == len(pairs)
    assert len({row[3] for row in frames}) == VARIANTS
    assert all(text.strip() and len(text) < 80 for _, text in pairs)
    assert not any(frame[0] == ACTS.index("pass") for frame in frames)


def test_registered_targets_cover_social_acts():
    supported = {tuple(row) for row, _ in targets()}
    r = Random(1194)
    for _ in range(800):
        _, u, v, request = sample(r)
        old = (r.choice(FEELINGS), r.choice(FEELINGS), r.choice(MODES))
        state, gates, kind, refs = transition(old, (1, 1, 1), 0, (u, v, request))
        if kind == "pass":
            continue
        a, b, c = refs
        code = (
            ACTS.index(kind),
            FEELINGS.index(state[0]) if a else 0,
            FEELINGS.index(state[1]) if b else 0,
        )
        for i in range(VARIANTS):
            assert code + (i,) in supported


def test_retired_preferences_and_dated_slots():
    first = ("sad", "happy", "listen")
    assert transition(first, (1, 1, 1), 0, ("angry", "keep", "plain"))[2] == "listen"
    assert transition(first, (1, 1, 1), 0, ("angry", "keep", "advice"))[2] == "advice"
    assert transition(first, (1, 1, 4), 0, ("angry", "keep", "plain"))[2] == "empathize"
    assert transition(first, (6, 1, 1), 0, ("keep", "keep", "ask_self"))[2] == "clarify"
    assert transition(first, (1, 1, 1), 1, ("keep", "keep", "compare"))[0] == [
        "unknown",
        "unknown",
        "open",
    ]
    assert transition(first, (1, 1, 1), 0, ("keep", "keep", "switch"))[0] == [
        "unknown",
        "unknown",
        "open",
    ]


def test_independent_and_transferred_feelings():
    report = ("angry", "tired", "open")
    state, gates, _, _ = transition(report, (1, 1, 1), 0, ("clear", "copy", "plain"))
    assert state == ["unknown", "angry", "open"]
    assert gates == ["clear", "copy", "clear"]
    assert transition(report, (2, 7, 1), 0, ("copy", "keep", "plain"))[2] == "clarify"


def test_state_bounds_and_gradients():
    model = AffectiveMemory()
    z = make(Random(15288), 8)
    error, _ = loss(model, z, False)
    error.backward()
    assert all(
        m.weight.grad is not None and torch.isfinite(m.weight.grad).all()
        for m in (*model.learn, model.revise[-1], model.act[-1])
    )
    model.eval()
    state, decision = model.step(None, "可以了", 1, 22)
    for row in state.rows.split((N, N, len(MODES)), dim=1):
        torch.testing.assert_close(row.sum(1), torch.ones(1))
    snapshot = state.rows.clone()
    model.step(state, "我还有点事", 2, 22)
    torch.testing.assert_close(state.rows, snapshot)
    with pytest.raises(ValueError):
        model.step(state, "嗯", 1, 22)
    with pytest.raises(ValueError):
        model.step(state, "嗯", 2, 21)
    with pytest.raises(ValueError):
        model.step(state, "噢" * 95, 2, 22)


def test_projection_does_not_turn_a_report_into_user_affect():
    def decision(action, change, salience):
        return AffectDecision(action, "nervous", "sad", "open", (1,), 0.99, "plain", change, salience)

    d = decision("acknowledge_other", ("retain", "current", "clear"), (0, 1, 0))
    social = d.project(None)
    assert social.metrics()["owner"] == "other"
    assert not bool(social.affect.any())
    d = decision("listen", ("current", "retain", "current"), (1, 0, 1))
    social = d.project(None).metrics()
    assert social["feeling"] == "anxious" and social["owner"] == "self" and social["request"] == "listen"
    d = decision("ask_self", ("retain", "retain", "clear"), (1, 0, 0))
    assert not bool(d.project(None).affect.any())


def test_ignored_peer_in_output():
    class Model:
        def speak(self, action, user, peer, variant):
            return user, peer

    event = AffectDecision(
        "ask_self",
        "angry",
        "happy",
        "open",
        (4,),
        0.986,
        "ask_self",
        ("retain", "retain", "clear"),
        (0.999, 0.03, 0.02),
        Model(),
    )
    assert event.realize() == ("angry", "unknown")
    event = AffectDecision(
        "pass",
        "angry",
        "happy",
        "open",
        (),
        0.95,
        "plain",
        ("retain", "retain", "clear"),
        (0.1, 0.1, 0.1),
        Model(),
    )
    assert event.realize() == ""
    assert event.project("marker") == "marker"
