from io import BytesIO

import pytest
import torch

from natlife.concept_trace import ConceptTrace
from natlife.native_binding import Proposal
from natlife.native_projection import LexicalProjection
from natlife.path_binder import Intent


class Bytes:
    vocab_size = 256

    def encode(self, text, allow_special):
        return list(text.encode())


def put(kind, name, value, extra=""):
    return Proposal("write", kind, name, extra, value, 0.995)


def look(kind, name, *next, mod=""):
    return Intent((Proposal("read", kind, name, mod, "", 0.999),), next, 0.999)


class Teacher:
    # These tests isolate storage and ignore language understanding.
    @staticmethod
    def interpret(cues):
        return cues if isinstance(cues, Intent) else Intent(tuple(cues), (), 0.995)


class Update:
    @staticmethod
    def update(value, previous, *args):
        return value * 0.55 if previous is None else value * 0.5 + previous * 0.5


def duration(history, age, burden):
    return (60 - age.float()) * 0.2 - burden.float() * 0.01


def fresh(n=6, seed=83209):
    return ConceptTrace(
        Teacher(), LexicalProjection(Bytes(), 0, seed), Update(), duration, short=n, long=n
    )


def read(m, q, day, **kwargs):
    trace = m.recall(q, day, **kwargs)
    if trace is None:
        return None
    code = m.basis(trace.result).argmax(-1).tolist()
    return bytes(code[: code.index(0)]).decode(), trace.links, trace.displaced


def test_multi_source_transfer_and_interventions():
    m = fresh()
    q = look("preference", "", "intention", "emotion")
    m.observe([put("emotion", "Rob", "happy"), put("emotion", "Tim", "tired")], 1, 1)
    m.observe([put("preference", "", "fish")], 1, 2)
    m.observe([put("intention", "fish", "Tim")], 1, 3)
    assert read(m, q, 1) == ("tired", ((2,), (3,), (1,)), ())
    for k in range(1, 4):
        assert read(m, q, 1, exclude={k}) is None
    for mode in ("all", "carry", "recent", "subject"):
        assert read(m, q, 1, without=mode) is None
    # Change only the binding in the middle; both emotions remain.
    m.observe([put("intention", "fish", "Rob")], 1, 4)
    assert read(m, q, 1) == ("happy", ((2,), (4,), (1,)), (3,))
    assert read(m, q, 1, exclude={3}) == read(m, q, 1)
    assert read(m, look("emotion", "Tim"), 1)[0] == "tired"


def test_repeated_queries_and_one_day_do_not_train_or_extend_evidence():
    m = fresh()
    cue = look("where", "x")
    assert m.observe([put("where", "x", "box")], 1, 1) == 1
    old = m.snapshot()
    for i in range(2, 12):
        assert read(m, cue, 1)[0] == "box"
        assert not m.observe([put("where", "x", "box")], 1, i)
    torch.testing.assert_close(old["values"], m.rows.values, rtol=0, atol=0)
    assert old["proof"] == m.snapshot()["proof"]
    assert read(m, cue, 25) is None and m.dynamic_parameters == 0
    with pytest.raises(ValueError):
        m.advance(3)


def test_cross_day_requires_learned_prior_and_tracks_new_corrections():
    q = look("where", "x", "where")
    for prior in (False, True):
        m = fresh()
        for day in (1, 3, 5):
            m.observe([put("where", "x", "box")], day, day * 2 - 1, without_prior=not prior)
            m.observe([put("where", "box", "loft")], day, day * 2, without_prior=not prior)
        assert read(m, q, 5)[0] == "loft"
        assert all(x.stable == prior for x in m.rows.proof)
        assert (
            read(m, q, 5, without="recent") is None
            if not prior
            else read(m, q, 5, without="durable") is None
        )
        if not prior:
            assert not read(m, q, 29)
            continue
        stream = BytesIO()
        torch.save(m.snapshot(), stream)
        stream.seek(0)
        assert b"loft" not in stream.getvalue()
        state = torch.load(stream, map_location="cpu", weights_only=True)
        copy = fresh()
        copy.restore(state)
        state["values"].zero_()
        assert read(copy, q, 29) == ("loft", ((1, 5, 9), (2, 6, 10)), ())
        assert read(copy, q, 29, without="recent")[0] == "loft"
        copy.observe([put("where", "box", "garage")], 30, 12)
        assert read(copy, q, 30) == ("garage", ((1, 5, 9), (12,)), (2, 6, 10))
        assert not read(copy, q, 30, without="recent")
        assert read(copy, q, 54) is None
        assert read(copy, look("where", "x"), 54)[0] == "box"
        assert read(copy, look("where", "x"), 500) is None
        assert copy.dynamic_parameters == 0


def test_condition_and_alias_isolation():
    m = fresh()
    m.observe([put("heard", "x", "a", "hall"), put("heard", "x", "b", "school")], 1, 1)
    m.observe([put("emotion", "a", "calm"), put("emotion", "b", "glad")], 1, 2)
    q = lambda place: look("heard", "x", "emotion", mod=place)
    assert read(m, q("hall"), 1)[0] == "calm"
    assert read(m, q("school"), 1)[0] == "glad"
    assert read(m, q(""), 1) is None
    assert not m.observe([put("emotion", "a", "sad"), put("emotion", "a", "glad")], 2, 3)
    assert read(m, q("hall"), 2)[0] == "calm"
    assert not m.observe([put("where", "s" * 40, "x"), put("where", "x", "d" * 25)], 2, 4)
    assert read(m, look("where", "s" * 40), 2) is None


def test_invalid_snapshot_cannot_corrupt_store_or_assert_durability():
    m = fresh()
    m.observe([put("where", "x", "y")], 1, 1)
    state = m.snapshot()
    state["proof"][0]["stable"] = True
    with pytest.raises(ValueError):
        m.restore(state)
    state = m.snapshot()
    state["values"][0, 0] = float("nan")
    with pytest.raises(ValueError):
        m.restore(state)
    with pytest.raises(ValueError):
        fresh(seed=72).restore(m.snapshot())
    assert read(m, look("where", "x"), 1)[0] == "y"


def test_noise_budget_and_cycles():
    m = fresh(2)
    m.observe([put("where", "x", "y")], 1, 1)
    m.observe([put("where", "y", "x")], 1, 2)
    assert read(m, look("where", "x", "where", "where"), 1) is None
    assert read(m, look("where", "x", "where"), 1) is None
    m.observe([put("where", "z", "x")], 1, 3)
    assert not read(m, look("where", "x"), 1)
    assert len(m.rows) == 2
    m.observe([], 1, 12000)
    assert not read(m, look("where", "z"), 1)
