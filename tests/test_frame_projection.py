"""Integration invariants for a directed relationship reader and the speech state."""

from datetime import date
from types import SimpleNamespace
from unittest.mock import Mock

from natlife.initiative_runtime import InitiatedConversation
from natlife.participant_frame import Read
from natlife.verbatim import Tape


def branch():
    # Use the real branch initializer, including optional memories introduced
    # after these tests. Only the expensive base components are stubs.
    import torch

    base = Mock()
    base.encoder = SimpleNamespace(
        events=0, pool=SimpleNamespace(weight=torch.zeros(1)), config=SimpleNamespace(d_model=8)
    )
    c = InitiatedConversation(
        SimpleNamespace(base=base, learning=None, reader=None, floor=None, resumption=None, frames=None)
    )
    c._converse = lambda *a, **k: {"text": "plain"}
    c._operate = lambda day, value, style, report, refs, *a: {
        "text": value,
        "style": style,
        "refs": refs,
    }
    return c


def test_release_encoder_only_during_hold():
    c = branch()
    c.system.floor = SimpleNamespace(sense=lambda *a: ("ordinary", "pass", None))
    c.system.resumption = SimpleNamespace(sense=lambda *a: ("release", "resume", None))
    assert c._floor_model() is c.system.floor and c._projection("")
    for action in ("quiet", "defer", "listen"):
        c.floor_action = action
        assert c._floor_model() is c.system.resumption and not c._projection("")
    c.floor_action = "pass"
    c.delayed = object()
    assert c._floor_model() is c.system.resumption and not c._projection("")


def test_new_role_memory_is_separate_from_permission_to_speak():
    c = branch()
    today = date(2027, 6, 10)

    def read(trace, text, turn, day, without):
        return (turn, day), Read("answer", (1, 3), "chain", "relay", "join", 0.9, True)

    c.system.frames = SimpleNamespace(step=read)
    c.floor_action = "defer"
    assert c.step("input", today)["text"] == "plain"
    assert c.frame_state == (1, today.toordinal())
    c.floor_action = "pass"
    c.active_role = "cat"
    c.turn = 2
    assert c.step("input", today)["text"] == "plain"
    assert c.frame_state[0] == 1
    c.active_role = "none"
    out = c.step("input", today)
    assert out == {"text": "answer", "style": "participants", "refs": (1, 3)}
    c.clear_plan(new_day=True)
    assert c.frame_state is None


def test_active_literal_mode_keeps_person_slots_untouched():
    c = branch()
    today = date(2028, 3, 7)
    c.tape = Tape(turn=1, mode=1, day=today.toordinal(), enabled=1)
    c.system.verbatim = SimpleNamespace(decide=lambda *a: None)
    c.system.frames = SimpleNamespace(step=lambda *a, **kw: (_ for _ in ()).throw(AssertionError()))
    c.turn = 1
    assert c.step("input", today)["text"] == "plain"
