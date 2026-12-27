from datetime import date
from random import Random
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from natlife.listening import EVENTS, Reply, Trace
from natlife.listening_edits import Edit, EditEncoder
from natlife.listening_edits_data import lessons
from natlife.listening_joint import SharedEncoder
from natlife.listening_revisit import remember, update
from natlife.quantity_net import code


def test_start_same_semantics_but_uses_evidence_for_revision():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(31)
        parent = SharedEncoder().eval()
        net = EditEncoder.transfer(parent.state_dict()).eval()
        x = code(["刚刚说错了", "刚刚说错了"])
        z = net.multi(*x, torch.tensor([1, 2]))
        for a, b in zip(z[:3], parent.joint(*x), strict=True):
            torch.testing.assert_close(a, b)
        assert not torch.equal(z[4][0], z[4][1])
        z[4].sum().backward()
        assert net.memory.weight.grad.abs().max() > 0
        assert next(net.blocks[0].parameters()).grad is not None


def test_synthetic_inversion_requires_different_predictions():
    r = Random(8748)
    n = 0
    for _ in range(500):
        rows = list(lessons(r))
        a, b = rows[1:3]
        assert a[0].text == b[0].text and a[2] != b[2]
        if a[3] == "correct":
            assert a[-1] == b[2] and b[-1] == a[2]
            n += 1
        else:
            assert a[-1] == b[-1] == "" and a[3] == b[3] == "clarify"
        assert all((y in EVENTS) == (k == "correct") for _, _, _, k, y in rows)
    assert 0 < n < 500


def session():
    d = date.today()
    state = remember(
        Trace(d.toordinal()),
        Reply("won", "open", "effort", "happy", "九天", (2, 3, 4), 0.94, (2, 3, 4)),
        5,
    )
    model = SimpleNamespace(
        reader=SimpleNamespace(edits=Mock(return_value=[Edit("correct", "lost", 0.98)])),
        voice=SimpleNamespace(render=Mock(return_value="新的判断")),
    )
    c = SimpleNamespace(
        system=SimpleNamespace(listening=model),
        turn=5,
        tape=None,
        sequence=10,
        listening_state=state,
        _operate=Mock(return_value={}),
        _hear_floor=Mock(return_value=(("ordinary", "pass", None), None)),
    )
    return d, state, model, c


def answer(c, state, day, kind="interaction"):
    return update(
        c, state, SimpleNamespace(text="刚才正好反了", kind=kind), day, None, None, "刚才正好反了"
    )


def test_confirmed_revision_supersedes_old_affect_but_not_time():
    day, state, model, c = session()
    result = answer(c, state, day)
    assert result["intention"] == "listen"
    revised = c.listening_state
    assert revised.answer.event == "lost" and not revised.answer.feeling
    assert revised.answer.refs == (2, 6) and revised.answer.selected == (2, 6, 0)
    assert state.answer.event == "won" and state.answer.feeling == "happy"
    assert c._operate.call_args.args[4] == (3, 6)
    c.turn = 6
    model.reader.edits.return_value = [Edit("recap", "", 0.95)]
    answer(c, revised, day)
    assert c._operate.call_args.args[4] == (2, 6)
    assert model.voice.render.call_args.args == ([("opening", "time"), ("minimal", "lost")], 10, "九天")


def test_dispute_never_becomes_a_false_opposite_or_recap():
    day, state, model, c = session()
    model.reader.edits.return_value = [Edit("clarify", "", 0.95)]
    answer(c, state, day)
    c.turn = 6
    model.reader.edits.return_value = [Edit("recap", "", 0.96)]
    answer(c, c.listening_state, day)
    assert model.voice.render.call_args.args[0] == [("edit", "clarify")]
    c.turn = 7
    model.reader.edits.return_value = [Edit("cancel", "", 0.98)]
    answer(c, c.listening_state, day)
    assert c.listening_state is None and c._operate.call_args.args[4] == (8,)


def test_no_retroactive_changes_outside_current_window():
    day, state, model, c = session()
    for kind in ("report", "material", "mixed"):
        assert answer(c, state, day, kind) is None
    assert answer(c, state, date.fromordinal(day.toordinal() + 1)) is None
    c.turn = 9
    assert answer(c, state, day) is None
    model.reader.edits.assert_not_called()
    c.turn = 5
    c._hear_floor.return_value = (("hold", "quiet", None), None)
    assert answer(c, state, day) is None
    model.voice.render.assert_not_called()
    assert c.listening_state == state
