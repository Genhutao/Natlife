import json
from datetime import date
from random import Random
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from natlife.listening import CUES, DEPTH, Clue, Link, Reply, Trace
from natlife.listening_contrast import contrast
from natlife.listening_course import histories
from natlife.listening_eval import cases
from natlife.listening_session import after, before
from natlife.listening_teacher import (
    ASKS,
    LABELS,
    accepted,
    form_task,
    grade,
    judge,
    order,
    plan,
    read,
)
from natlife.listening_voice_fit import examples
from natlife.utterance_scope import Scope, Span


def cue(value):
    return Clue(tuple(float(x == value) for x in CUES))


def test_episode_clues_are_immutable_and_local():
    a = Trace().add(101, 1, cue("wait"))
    b = a.add(101, 2, cue("lost"))
    assert a.rows == ((1, cue("wait")),)
    assert b.add(102, 3, cue("won")).rows == ((3, cue("won")),)
    assert b.add(101, 11, cue("other")).rows == ((11, cue("other")),)
    assert b.add(101, 2, cue("won")).rows == ((1, cue("wait")), (2, cue("won")))
    assert len(b.rows) == 2 and not hasattr(b.rows[0][1], "text")


def test_source_attention_null_and_gradients():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(711)
        net = Link()
        x = torch.zeros(2, DEPTH + 1, len(CUES))
        x[:, -1] = torch.tensor(cue("why").prob)
        x[1, -2] = torch.tensor(cue("lost").prob)
        p, a = net(x)
        assert p.shape == (2, 3, DEPTH + 1)
        assert p[0].softmax(-1)[:, 0].eq(1.0).all()
        assert p[1].softmax(-1)[:, 1:-1].eq(0.0).all()
        a.sum().backward()
        assert net.match[0].weight.grad.abs().max() > 0
        assert net.update.weight_ih_l0.grad.abs().max() > 0


def test_curriculum_shapes_labels_and_negatives():
    rng = Random(322)
    for c in (contrast(rng) for _ in range(1500)):
        assert c.label in CUES and len(c.text) > 0
        assert 0 <= c.start <= c.stop <= len(c.text)
    for hist, pos, y in histories(rng, 2000):
        assert len(hist) == DEPTH + 1
        assert len(pos) == 3 and min(pos) >= 0 and max(pos) <= DEPTH
        if y:
            assert pos[1] > 0
    assert len(examples()) == len(set(k for k, s in examples()))
    assert {s.group for s in cases()} == {
        "event",
        "feeling",
        "investment",
        "unrelated",
        "empty",
        "withdraw",
        "correction",
    }


def test_blind_review_inverts_presentation_and_rejects_bad_shapes():
    record = [f"用户消息是第{i}句" for i in range(8)]
    orders = set()
    for n in range(22):
        t = form_task(n, 11235)
        answers = read(t, json.dumps(record))
        review = judge(t, answers)
        permutation = order(t.uid)
        orders.add(permutation)
        a, b, j, *_ = plan(n, 11235)
        results = [f"{LABELS[v]}|{ASKS[j]}|好" for v in (a, b)]
        checked = grade(review, json.dumps([results[k] for k in permutation]))
        assert accepted(n, 11235, checked) == (True, True)
        checked[0][-1] = "差"
        assert accepted(n, 11235, checked) == (False, True)
    assert len(orders) == 2
    with pytest.raises(ValueError):
        read(t, json.dumps(record[:6]))
    with pytest.raises(ValueError):
        read(t, json.dumps([record[0]] * 8))
    with pytest.raises(ValueError):
        grade(review, json.dumps(["未知|标签|差"] * 2))


def session():
    now = date.today().toordinal()
    model = SimpleNamespace(
        reader=SimpleNamespace(read=Mock(return_value=[cue("open")])),
        decide=Mock(return_value=Reply("lost", "open", "effort", "", "", (2, 3), 0.98, (2, 3, 0))),
        voice=SimpleNamespace(say=Mock(return_value="候选内容")),
    )
    state = Trace().add(now, 2, cue("effort")).add(now, 3, cue("lost"))
    c = SimpleNamespace(
        listening_state=state,
        active_role="none",
        turn=3,
        floor_action="defer",
        system=SimpleNamespace(listening=model),
        sequence=3,
        tape=None,
        _hear_floor=Mock(return_value=(("release", "resume", None), None)),
        _operate=Mock(return_value={"style": "listening"}),
    )
    return c


def scope(kind="interaction"):
    return Scope(kind, 0.995, (Span(kind, 0, 2, 0.994, "你说"),))


def test_reported_invitation_is_not_our_floor():
    c = session()
    d = date.today()
    assert before(c, scope("report"), "你说", d, None, None) is None
    assert before(c, Scope("material", 1), "你说", d, None, None) is None
    assert c.listening_state.rows[-1][0] == 3
    c.system.listening.decide.assert_not_called()
    c._hear_floor.assert_not_called()
    c._operate.assert_not_called()


def test_no_retroactive_speech_or_cross_role():
    c = session()
    d = date.today()
    c._hear_floor.return_value = (("hold", "quiet", None), None)
    assert before(c, scope(), "你说", d, None, None) is None
    c._operate.assert_not_called()
    c.system.listening.voice.say.assert_not_called()
    c.active_role = "cat"
    after(c, d, scope(), None, dict(style="theatre"))
    assert c.listening_state is None
    c = session()
    result = before(c, scope(), "你说", d, None, None)
    assert result["resumed"] == 3 and c.listening_state.answered == 4
    c._operate.assert_called_once()
    assert c._operate.call_args.args[4] == (2, 3)
    c.turn = 6
    assert before(c, scope(), "你说", d, None, None) is None
    assert c.listening_state is None


def test_material_after_release_does_not_rewrite_or_refresh_answered_episode():
    c = session()
    d = date.today()
    before(c, scope(), "说吧", d, None, None)
    state = c.listening_state
    c.turn, c.floor_action = 5, "pass"
    after(c, d, Scope("material", 1), None, dict(style="language"))
    assert c.listening_state is state and state.answered == 4
    c.turn = 6
    after(c, d, Scope("material", 1), None, dict(style="language"))
    assert c.listening_state is None


def test_an_actual_hold_wins_over_unrelated_directed_tasks():
    from natlife.listening_session import opening

    c = session()
    c.suspended = c.delayed = None
    c.floor_action = "pass"
    c.system.listening.reader.suggest = Mock(return_value=("hold", "quiet", None))
    assert opening(c, scope())
    assert not opening(c, scope("report"))
    assert not opening(c, scope("material"))
    c.delayed = ("pending",)
    assert not opening(c, scope())
    c.delayed = None
    c.system.listening.reader.suggest.return_value = ("ordinary", "pass", None)
    assert not opening(c, scope())


def test_retract_only_references_cancellation_even_across_quoted_interruption():
    c = session()
    d = date.today()
    m = c.system.listening
    m.reader.read.return_value = [cue("cancel")]
    m.voice.render = Mock(return_value="撤回确认")
    assert before(c, scope("report"), "引用", d, None, None) is None
    assert len(c.listening_state.rows) == 2
    assert before(c, scope(), "撤回", d, None, None) is None
    assert c.listening_state.rows == ((4, cue("cancel")),)
    c.turn = 4
    assert before(c, Scope("material", 1), "引文", d, None, None) is None
    c.turn = 5
    m.reader.read.return_value = [cue("open")]
    result = before(c, scope(), "请说", d, None, None)
    assert result["floor"] == "resume" and c.listening_state is None
    assert c._operate.call_args.args[4] == (4,)
    m.decide.assert_not_called()
    m.voice.say.assert_not_called()
    m.voice.render.assert_called_once()


def test_scope_and_speech_training_do_not_use_quoted_retractions_as_user_cues():
    from natlife.listening import ListenEncoder
    from natlife.listening_joint import LABELS, SharedEncoder
    from natlife.listening_revision import sample
    from natlife.quantity_net import code

    r = Random(34586)
    for _ in range(100):
        rows = sample(r)
        assert {k for _, k, label in rows if label == "cancel"} == {"interaction"}
        assert all(label == "other" for _, k, label in rows if k in ("material", "report"))
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        parent = ListenEncoder().eval()
        new = SharedEncoder.extend(parent).eval()
        inputs = code(["你还记得吗", "等我一下"])
        z, p, c = new.joint(*inputs)
        y, q = parent(*inputs)
        assert c.shape == (2, len(LABELS))
        torch.testing.assert_close(z, y)
        torch.testing.assert_close(p, q)
