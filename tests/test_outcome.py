from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from natlife.outcome_language import Event, decode, parse
from natlife.outcome_memory import Experience, Proposal, address, decide, observe
from natlife.outcome_sim import forecast, streams
from natlife.outcome_update import Optimizer


@pytest.fixture
def graph():
    g = torch.Generator().manual_seed(912)
    return SimpleNamespace(embedding=F.normalize(torch.randn(22024, 64, generator=g), dim=-1))


@pytest.fixture
def net():
    n = Optimizer()
    for p in n.parameters():
        p.data.zero_()
    return n.eval()


def event(action="observe", aspect="time", reward="good", context="读书", method="出声读"):
    return Event(action, aspect, reward, context, method)


def query(aspect="time", context="读书"):
    return Event("compare", aspect, "none", context, "出声读", "默读")


def practice(n, g, days=3, other=False):
    m = Experience()
    t = 0
    for d in range(1, days + 1):
        for j, k in enumerate(("出声读", "默读")):
            t += 1
            e = event(method=k, reward="bad" if j ^ other else "good")
            m, _, _ = observe(n, g, m, e, t, d)
    return m


def test_different_days_only_and_sources(net, graph):
    m = practice(net, graph, 2)
    assert decide(net, graph, m, query(), 5, 3).status == "early"
    before = m.packed()
    for i in range(5, 105):
        m, row, code = observe(net, graph, m, event(), i, 2)
        assert code == "duplicate"
    assert torch.equal(before[0][3], row.matrix)
    assert not decide(net, graph, m, query(), 105, 3).word
    m = practice(net, graph)
    vote = decide(net, graph, m, query(), 7, 5)
    assert vote.word == "出声读"
    assert vote.sources() == tuple(range(1, 7))
    assert not decide(net, graph, m, query("mood"), 8, 5).word
    assert not decide(net, graph, m, query(context="听歌"), 8, 5).word
    assert not decide(net, graph, m, query(), 8, 305).word
    assert not decide(net, graph, m, query(), 5008, 5).word


def test_only_matrix_changes_answer(net, graph):
    m = practice(net, graph)
    flip = practice(net, graph, other=True)
    rows = tuple(replace(x, matrix=y.matrix) for x, y in zip(m.rows, flip.rows, strict=True))
    who = Event("recommend", "time", "none", "读书")
    assert decide(net, graph, m, who, 7, 4).word == "出声读"
    assert decide(net, graph, Experience(rows), who, 7, 4).word == "默读"
    for how in ("weights", "cue", "content"):
        assert not decide(net, graph, m, who, 7, 4, without=how).word
    assert not decide(
        net,
        graph,
        Experience(tuple(replace(x, matrix=torch.zeros_like(x.matrix)) for x in m.rows)),
        who,
        7,
        4,
    ).word


def test_same_day_conflict_and_contradiction(net, graph):
    m = practice(net, graph)
    amended, _, status = observe(net, graph, m, event(reward="bad"), 7, 3)
    assert status == "conflict"
    assert decide(net, graph, amended, query(), 8, 3).status == "conflict"
    assert decide(net, graph, m, query(), 8, 3).word == "出声读"
    assert decide(net, graph, amended, query(), 8, 3).sources() == tuple(range(1, 8))
    m = Experience.unpack(amended.packed(), 3, 7)
    assert m.rows[0].dispute == 7
    with pytest.raises(ValueError):
        Experience.unpack(amended.packed(), 3, 6)


def test_open_request_preserves_conflict_after_reloading(net, graph):
    ready = practice(net, graph)
    free = Event("recommend", "time", "none", "读书")
    amended, _, _ = observe(net, graph, ready, event(reward="bad"), 7, 3)
    loaded = Experience.unpack(amended.packed(), 3, 7)
    for m in (amended, loaded):
        vote = decide(net, graph, m, free, 8, 3)
        assert vote.status == "conflict" and not vote.word
        assert vote.sources() == tuple(range(1, 8))
        assert vote.sources() == decide(net, graph, m, query(), 8, 3).sources()
    # A dispute about an incidental alternative cannot override the two
    # established choices, and does not retroactively affect the original.
    first, _, _ = observe(net, graph, ready, event(method="跟读"), 7, 3)
    clash, _, _ = observe(net, graph, first, event(method="跟读", reward="bad"), 8, 3)
    vote = decide(net, graph, clash, free, 9, 3)
    assert vote.status == "recommend" and vote.word == "出声读"
    assert vote.sources() == tuple(range(1, 7))
    assert all(not row.contested for row in ready.rows)


def test_feedback_focus_and_serialization(net, graph):
    m = practice(net, graph)
    p = Proposal(address("读书"), address("出声读"), 1, 4, 7, (1, 2, 3, 4, 5, 6))
    m = replace(m, proposal=p)
    e = Event("feedback", "mood", "bad")
    v, row, _ = observe(net, graph, m, e, 9, 4)
    assert row.aspect == 3 and row.sources() == (7, 9)
    assert row.emit(graph) == "出声读"
    assert observe(net, graph, m, e, 10, 4)[2] == "unbound"
    assert observe(net, graph, m, e, 8, 5)[2] == "unbound"
    restored = Experience.unpack(m.packed(), 4, 7)
    assert restored.proposal is None
    assert decide(net, graph, restored, query(), 8, 4).word == "出声读"
    assert restored.parameters() == m.parameters()
    assert v.parameters() > m.parameters()
    assert not any(isinstance(x, str) for row in m.packed() for x in row)
    for bad in [
        m.packed() * 2,
        [tuple(float("nan") * z if torch.is_tensor(z) else z for z in m.packed()[0])],
    ]:
        with pytest.raises(ValueError):
            Experience.unpack(bad, 4, 7)


def test_parser_reject_invalid_spans_and_future(net, graph):
    assert parse(None, ["", "a" * 95]) == [None, None]
    assert decode("甲乙丙", [1, 1, 2, 2, 3, 3]) == ("甲", "乙", "丙")
    assert decode("甲乙丙", [1, 2, 2, 3, 0, 0]) is None
    assert decode("甲乙丙", [1, 4, 0, 0, 0, 0]) is None
    assert not event("compare").valid()
    with pytest.raises(ValueError):
        observe(net, graph, Experience(), query(), 1, 1)
    with pytest.raises(ValueError):
        decide(net, graph, practice(net, graph), query(), 6, 4)


def test_meta_rule_is_causal_and_symmetric(net):
    stream = streams(torch.Generator().manual_seed(217), 12, 9)
    y = forecast(net, stream)
    changed = [x.clone() for x in stream]
    changed[3][4:] *= -1
    assert torch.equal(forecast(net, changed)[:4], y[:4])
    changed[3][:4] *= -1
    torch.testing.assert_close(forecast(net, changed), -y)
    assert torch.any(forecast(net, stream, no_previous=True)[1:] != y[1:])
