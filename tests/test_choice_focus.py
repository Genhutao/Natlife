"""Discussing a proposal preserves focus without manufacturing completion."""

from types import SimpleNamespace

from natlife.action_follow import Action
from natlife.purpose_session import observe
from natlife.timeline import symbols


def test_discussing_a_request_changes_only_its_focus():
    def proposal(s):
        return SimpleNamespace(turn=2, role="cat", program=SimpleNamespace(display=lambda: s))

    current = Action(
        2, 45, "math", tuple(symbols("83+2")), role="cat", updated=2, decision="tease", refs=(2,)
    )
    previous = Action(
        1, 35, "math", tuple(symbols("83+2")), role="cat", updated=1, decision="answer", completed=1
    )
    old = (previous, current)
    c = SimpleNamespace(turn=3, request_record=proposal("83+2"))
    args = dict(action="why", recognized=True, committed=False, prior=True, executed=False)
    after = observe(old, c, args, 65, "request")
    assert after[0] is previous
    assert after[1].updated == 3 and current.updated == 2
    assert not after[1].completed and not after[1].told
    assert after[1].at == current.at and after[1].turn == current.turn
    assert after[1].refs == current.refs and after[1].decision == "tease"
    for key in ("prior", "recognized"):
        assert observe(old, c, dict(args, **{key: False}), 65, "request") == old
    assert observe(old, c, dict(args, executed=True), 65, "request") == old
    c.request_record = proposal("9+4")
    assert observe(old, c, args, 65, "request") == old
    c.request_record = proposal("83+2")
    c.request_record.role = "none"
    assert observe(old, c, args, 65, "request") == old
    assert observe(old, c, dict(args, action="cancel"), 65, "request") == ()
