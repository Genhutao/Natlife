"""Protocol invariants independent from neural language quality."""

from dataclasses import replace
from random import Random

import pytest
import torch

from natlife.participant_frame import MAX_AGE, MAX_EVENTS, Frames, Parse
from natlife.participant_frame_compose import sample as compose
from natlife.participant_frame_lessons import sample
from natlife.participant_frame_vary import sample as vary
from natlife.participant_frame_voice import CONCEPTS, VIEWS
from natlife.participant_net import Reader, batch


class Projection:
    def render(self, act, values, variant):
        return "/".join(values[CONCEPTS.index(k)] for k in VIEWS[act])


def record(a="", b="", c="", body="", edit="new", role="relay", act="none", mentioned=(False, False)):
    names = (a, b, c)
    persons = tuple({"": "absent", "我": "user", "你": "agent"}.get(n, "name") for n in names)
    return Parse(role, edit, act, (*names, body), persons, mentioned, 0.98, 0.98)


@pytest.fixture
def frames():
    return Frames(None, Projection())


def test_two_independent_paths_with_conflicting_actor(frames):
    state, response = frames.apply(None, record("甲", "乙", "丙"), 1, 77)
    assert response.text == "甲/乙/丙" and response.sources == (1,)
    state, _ = frames.apply(state, record("甲", "丁", "戊"), 2, 77)
    _, a = frames.apply(state, record("甲", act="via", edit="read"), 3, 77)
    assert a.act == "ambiguous" and not a.sources and not a.known
    _, b = frames.apply(state, record("甲", c="丙", act="via", edit="read"), 4, 77)
    assert b.text == "乙" and b.sources == (1,)
    _, c = frames.apply(state, record(b="丁", c="丙", act="source", edit="read"), 4, 77)
    assert not c.known and not c.sources


def test_join_patch_and_inversion_require_independent_sources(frames):
    first, out = frames.apply(None, record("甲", "乙"), 1, 100)
    assert out.act == "incomplete"
    _, bad = frames.apply(first, record(b="丁", c="丙", edit="join"), 2, 100)
    assert bad is None
    joined, out = frames.apply(first, record(b="乙", c="丙", edit="join"), 3, 100)
    assert out.text == "甲/乙/丙" and out.sources == (1, 3)
    amended, out = frames.apply(joined, record(c="丁", edit="patch"), 4, 100)
    assert out.text == "甲/乙/丁" and out.sources == (1, 4)
    _, out = frames.apply(amended, record(edit="invert"), 5, 100)
    assert out.text == "丁/乙/甲" and out.sources == (1, 4, 5)
    _, old = frames.apply(joined, record(act="chain", edit="read"), 5, 100)
    assert old.text == "甲/乙/丙" and old.sources == (1, 3)
    _, unjoined = frames.apply(first, record(b="乙", c="丙", edit="join"), 3, 100, without="join")
    assert unjoined is None


def test_quote_deictic_perspective_is_not_a_global_text_replace(frames):
    state, _ = frames.apply(None, record("我", "乙", "你"), 1, 4)
    state, r = frames.apply(
        state, record(body="我问过你「要不要」", edit="patch", mentioned=(True, True)), 2, 4
    )
    assert r.text == "你/乙/我"
    for act, value, refs in (
        ("speaker", "你", (1, 2)),
        ("listener", "我", (1, 2)),
        ("quote", "我问过你「要不要」", (2,)),
        ("forward", "我/你/我问过你「要不要」", (1, 2)),
    ):
        _, out = frames.apply(state, record(edit="read", act=act), 4, 4)
        assert out.text == value and out.sources == refs
        report = out.report()
        assert "我问过你" not in str(report) and report["confidence"] > 0.8
    state, _ = frames.apply(state, record(body="这儿好冷", edit="patch"), 5, 4)
    _, out = frames.apply(state, record(edit="read", act="speaker"), 6, 4)
    assert not out.sources and not out.known and out.act == "no_referent"


def test_teaching_followups_expire_even_when_asked_repeatedly(frames):
    state, _ = frames.apply(None, record("我", "", "你", "制作钟表", role="teach"), 1, 55)
    for i in range(2, MAX_AGE + 2):
        state, r = frames.apply(state, record(role="teach", edit="read", act="pair"), i, 55)
        assert r.text == "你/我" and r.sources == (1,)
    for day, t in ((56, 2), (55, MAX_AGE + 2)):
        expired, r = frames.apply(state, record(role="teach", edit="read", act="pair"), t, day)
        assert not expired.entries and r.act == "missing" and not r.sources


def test_unknown_and_duplicate_roles_are_not_stored(frames):
    event = record("甲", "乙", "丙")
    for t in (
        None,
        replace(event, confidence=0.53),
        replace(event, anchor=0.01),
        record("甲", "甲", "丙"),
        record(a="甲"),
        replace(event, act="teacher"),
    ):
        state, read = frames.apply(None, t, 1, 99)
        assert not state.entries and read is None


def test_parallel_observation_carries_speech_without_editing_prior_message(frames, monkeypatch):
    import natlife.participant_frame as frame_model

    inputs = {
        "drop": record("甲", "乙", "丙"),
        "a": record("甲", "乙", "丙", "甲的留言"),
        "edit": record(c="丁", edit="patch"),
        "ask": record(edit="read", act="quote"),
        "uncertain": replace(record("甲", "乙", "丙", "另一条留言"), anchor=0.06),
    }
    monkeypatch.setattr(frame_model, "parse", lambda net, texts: [inputs[x] for x in texts])
    assert frames.alongside(None, "drop", 1, 500) == (None, None)
    state, read = frames.alongside(None, "a", 1, 500)
    assert read["sources"] == [1] and "甲的留言" not in str(read)
    for key in ("drop", "edit", "ask", "uncertain"):
        after, projection = frames.alongside(state, key, 2, 500)
        assert after is state and projection is None
    _, spoken = frames.apply(state, record(edit="read", act="forward"), 3, 500)
    assert spoken.sources == (1,) and spoken.text == "丙/甲/甲的留言"


def test_bounded_without_focus(frames):
    state = None
    for i in range(MAX_EVENTS + 4):
        state, _ = frames.apply(state, record(str(i), f"中{i}", f"终{i}"), 1 + i, 3)
        assert len(state.entries) <= MAX_EVENTS
    _, r = frames.apply(state, record(act="target", edit="read"), MAX_EVENTS + 5, 3, without="memory")
    assert not r.known and not r.sources


@pytest.mark.parametrize("generate", [sample, vary, compose])
def test_language_samples_preserve_pointer_bounds(generate):
    r = Random(53269)
    for _ in range(400):
        row = generate(r)
        assert 1 <= len(row.text) <= 94
        pairs = list(zip(row.bounds[::2], row.bounds[1::2], strict=True))
        assert all((a, b) == (0, 0) or 1 <= a <= b <= len(row.text) for a, b in pairs)
        assert all(bool(a) == bool(p) for (a, _), p in zip(pairs[:3], row.persons, strict=True))
        if row.family == "pass":
            assert not any(row.bounds) and row.act == "none"


def test_reader_padding_does_not_change_shorter_event_features():
    with torch.inference_mode():
        model = Reader().eval()
        a = "丁想让戊跟着他学。"
        b = "你昨天提到有人给陌生人捎一条非常长的信息，想起具体是什么了吗？"
        alone = model(batch([a]))
        padded = model(batch([a, b]))
        for i, (x, y) in enumerate(zip(alone, padded, strict=True)):
            if i == 3:
                y = y[:, :, : x.shape[2]]
            torch.testing.assert_close(x[0], y[0], atol=2e-5, rtol=1e-4)
