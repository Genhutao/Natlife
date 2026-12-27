"""Do not let a mention act through an unrelated conversational specialist."""

from datetime import date
from types import SimpleNamespace as Obj
from unittest.mock import Mock, patch

import pytest
import torch
from pydantic import ValidationError

from natlife.dialogue_web import Event, ScopedEvent
from natlife.scoped_turn import load_scope, reported, step
from natlife.utterance_scope import Scope, ScopeNet, Span, UtteranceScope
from natlife.verbatim import Tape


def scene(scope):
    def operate(day, value, style, report, refs, a, variant):
        c.turn += 1
        c.floor_action = "pass"
        c.delayed = None
        return dict(text=value, style=style, operation=report, sources=list(refs), outgoing=True)

    system = Obj(utterance_scope=Obj(read=lambda _: scope), day_reader=object(), episode_graph=None)
    c = Obj(
        system=system,
        turn=2,
        tape=None,
        suspended=None,
        delayed=None,
        episodes=None,
        active_role="none",
        floor_action="pass",
        floor_cue="ordinary",
        _read_turn=Mock(return_value={}),
        _operate=operate,
    )
    return c


def test_event_width_is_opt_in():
    raw = "桐" * 220
    with pytest.raises(ValidationError):
        Event(action="say", text=raw)
    assert ScopedEvent(action="say", text=raw).text == raw
    with pytest.raises(ValidationError):
        ScopedEvent(action="say", text="图" * 385)
    with pytest.raises(ValidationError):
        ScopedEvent(action="undo", text="长句", turn=1)


def test_material_only_generates_and_cannot_mutate_experience():
    c = scene(Scope("material", 0.95))
    with patch("natlife.scoped_turn.decode", return_value=("测试译文", 32, 9)) as decoder:
        out = step(c, "待处理文本", date.today(), None, None)
    assert out["text"] == "测试译文" and out["sources"] == [3]
    assert out["utterance_scope"]["spans"] == [] and not out["operation"]["committed"]
    decoder.assert_called_once_with(c.system.day_reader, "待处理文本")
    c._read_turn.assert_not_called()


def test_mixed_uses_unicode_boundaries_before_all_memory_readers():
    raw = "🔮小说说她已离开。我看到的是她还在餐厅。"
    start = raw.index("我")
    c = scene(Scope("mixed", 0.99, (Span("assertion", start, len(raw), 0.99, raw[start:]),)))
    day = date.today()
    result = step(c, raw, day, 1, None)
    c._read_turn.assert_called_once_with(raw[start:], day, variant=1, idea=None)
    assert "text" not in result["utterance_scope"]["spans"][0]
    assert result["utterance_scope"]["spans"][0]["start"] == start


def test_quoted_release_does_not_resume_or_delete_pending_turn():
    c = scene(Scope("material", 0.99))
    c.floor_action = "defer"
    c.delayed = (2, "old")
    with patch("natlife.scoped_turn.decode") as decoder:
        out = step(c, "翻译一下：你接着说吧。", date.today(), None, None)
    assert c.delayed == (2, "old") and c.floor_action == "defer" and not out["outgoing"]
    decoder.assert_not_called()
    c._read_turn.assert_not_called()


@pytest.mark.parametrize("pending", [None, "suspended", "delayed"])
def test_resume_was_delivered_unless_a_plan_remains(pending):
    c = scene(Scope("material", 0.99))
    c.floor_action = "resume"
    if pending:
        setattr(c, pending, (2, "old"))
    with patch("natlife.scoped_turn.decode", return_value=("独立译文", 11, 3)) as decoder:
        out = step(c, "翻译：有人说先别开口。", date.today(), None, None)
    if pending:
        decoder.assert_not_called()
        assert not out["outgoing"] and getattr(c, pending) == (2, "old")
    else:
        decoder.assert_called_once()
        assert out["text"] == "独立译文" and out["outgoing"]
        assert not out["operation"]["committed"]


def test_reporting_requires_consistent_modality_not_an_old_report():
    c = scene(None)
    reading = Obj(committed=True, sources=(1, 3))
    trace = Obj(rows=(Obj(turn=1, mode="report"), Obj(turn=3, mode="verified")))
    c.system.places = Mock()
    c.system.places.step.return_value = (trace, reading)
    assert reported(c, "转述", 10, 0) is None
    trace.rows[-1].mode = "report"
    assert reported(c, "转述", 10, 0)[:2] == ("place_state", trace)
    c.active_role = "cat"
    assert reported(c, "转述", 10, 0) is None


def test_reported_type_cannot_mutate_when_generating_other_realities():
    c = scene(
        Scope(
            "mixed",
            0.96,
            (Span("report", 0, 2, 0.96, "听闻"), Span("assertion", 6, 10, 0.97, "亲眼见到")),
        )
    )
    with patch("natlife.scoped_turn.decode", return_value=("好的", 22, 3)):
        out = step(c, "听闻，但其实亲眼见到", date.today(), None, None)
    assert not out["operation"]["committed"]
    c._read_turn.assert_not_called()


def test_copy_before_general_language():
    c = scene(Scope("material", 0.99))
    c.tape = Tape()
    from natlife.verbatim import Literal

    c.system.verbatim = Mock()
    c.system.verbatim.decide.return_value = Literal("span", "红茶", 0.99, 3, 0, 3, 5)
    with patch("natlife.scoped_turn.decode") as decoder:
        out = step(c, "复读：红茶", date.today(), None, None)
    assert out["text"] == "红茶" and out["style"] == "verbatim"
    decoder.assert_not_called()
    c._read_turn.assert_not_called()


def test_attributed_scene_report_uses_read_only_role_path_before_language():
    c = scene(Scope("report", 0.99, (Span("report", 0, 7, 0.99, "她说她想吃饭"),)))
    c.active_role = "cat"
    c.system.stage_view = object()
    c._projection = Mock(return_value=("ordinary", "pass", None))
    from natlife.stage_view import Proposal

    proposal = Proposal(
        "刚刚你说，想吃饭的是她。",
        (1, 3),
        dict(event="word_use", intent="stage_view", move="reported_want", confidence=0.99),
        witness=object(),
    )
    with patch("natlife.stage_view.reported", return_value=proposal):
        out = step(c, "她说她想吃饭", date.today(), None, None)
    assert out["text"] == proposal.text and out["style"] == "word_use"
    assert out["sources"] == [1, 3] and c.witness is proposal.witness
    c._read_turn.assert_not_called()


def test_scope_boundaries_and_batch():
    with torch.random.fork_rng():
        torch.manual_seed(93)
        model = UtteranceScope(ScopeNet(tuple("今天天气不错".replace("天天", "天"))))
        texts = ["今", "今天天气不错", "", "天气" * 250]
        batch = model.read_many(texts)
        for before, after in zip(batch, [model.read(t) for t in texts], strict=True):
            assert before.kind == after.kind and before.text == after.text
            assert before.confidence == pytest.approx(after.confidence, abs=1e-5)
        for row in batch[2:]:
            assert not row.text and not row.spans and row.confidence == 0
    with pytest.raises(ValueError):
        load_scope("../bad")
