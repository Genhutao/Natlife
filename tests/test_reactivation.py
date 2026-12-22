"""No checkpoint, credential, or server needed to exercise the slow-read lifecycle."""

from dataclasses import replace
from datetime import date
from types import SimpleNamespace

import pytest
import torch

from natlife.attention_stream import Proposal, assess, clear_recall, freeze
from natlife.cue_archive import Trace, fetch
from natlife.growth_memory import Experience, Path, codes
from natlife.growth_session import Acquired, Attention, Cue, Learning
from natlife.reactivation import Effort, Recollection, Reinstater, substantiated
from natlife.reactivation_train import study
from natlife.spreading import Evidence

DAY = date(2025, 11, 15)
A, B, C = (codes(w) for w in ("围巾", "布袋", "衣柜"))
Q = Cue(A, "where", 3, DAY.toordinal())
PROOF = Recollection(A, Q.act, Q.turn, Q.day, Effort(4, 1.0), (1, 2))
ANSWER = Path(True, (1, 2), (B, C), 0.98, relations=(0, 1))
BLANK = Path(False, (), (), 0.01)


def demo():
    def lookup(m, k, q, d, without="", *, effort=None):
        return ANSWER if effort and effort.steps == 4 and k == A else BLANK

    mem = Experience(archive=(Trace(A, B, 0, Q.day - 7, 0.13, 1), Trace(B, C, 1, Q.day - 7, 0.09, 2)))
    graph = SimpleNamespace(reactivation=True, query=lookup, spread=True)
    policy = SimpleNamespace(consider=lambda *args: ("report", 0.96))
    return SimpleNamespace(
        acquired=Acquired(mem, Attention(question=Q, open_request=Q, recent=Q)),
        system=SimpleNamespace(learning=Learning(graph, None, None, policy, {})),
        drive=None,
        turn=3,
        open=True,
        simulation=None,
        floor_action="pass",
        active_role="none",
        cue=None,
        affect_trace=None,
        concepts=SimpleNamespace(state=None),
    )


def proposal(c):
    frame = freeze(c, DAY, {"focus": {"evidence": "unknown"}})
    return Proposal(7, replace(frame, recall=PROOF))


def live():
    return SimpleNamespace(epoch=7, level="deep", ready=True)


def test_effort_and_weighted_sources():
    for n, e in ((0, 1.0), (5, 1.0), (True, 1.0), (1, 0.0), (1, 1.1), (1, float("nan"))):
        with pytest.raises(ValueError):
            Effort(n, e)
    assert substantiated(ANSWER)
    for p in (
        BLANK,
        replace(ANSWER, confidence=0.84),
        replace(ANSWER, guessed=B),
        replace(ANSWER, evidence=Evidence(bounded=True)),
        replace(ANSWER, evidence=Evidence(alternatives=((6, 7),))),
    ):
        assert not substantiated(p)


def test_agenda_advance_cannot_install_its_own_result():
    c = demo()
    frame = freeze(c, DAY, {"focus": {"evidence": "unknown"}})
    # Choose only the highest salience. A forced join can never run a slow round.
    policy = SimpleNamespace(decide=lambda x: (max(range(len(x)), key=lambda i: x[i][1]), 0.9, 0.9, 1))
    frame, fast = assess(policy, frame, c.system, "deep", join_only=True)
    assert fast["kind"] != "recollect"
    for i in range(1, 5):
        frame, r = assess(policy, frame, c.system, "deep")
        assert r["kind"] == "recollect" and r["details"]["step"] == i
        assert r["details"]["confirmed"] == (i == 4)
        assert c.acquired.attention.recall is None
    assert frame.recall == PROOF and set(r["sources"]) == {1, 2, 3}
    assert Proposal(7, frame).attach(c, DAY, live(), True)
    out = c.system.learning.idle(c.acquired, 3, Q.day, True, True)
    assert out.response.evidence == "recalled" and out.response.sources == (3, 1, 2)
    assert c.system.learning.idle(out.state, 3, Q.day, True, True) is None
    assert out.state.memory is frame.acquired.memory


@pytest.mark.parametrize("condition", ["interrupt", "date", "reset", "turn", "off", "paused", "other"])
def test_stale_work_is_never_delivered(condition):
    c, stream = demo(), live()
    item = proposal(c)
    day = DAY
    if condition == "interrupt":
        stream.epoch += 1
    elif condition == "date":
        day = date(2025, 11, 16)
    elif condition == "reset":
        c.acquired = c.acquired.clear()
    elif condition == "turn":
        c.turn += 1
    elif condition == "off":
        stream.level = "off"
    elif condition == "paused":
        stream.ready = False
    elif condition == "other":
        c = demo()
    assert not item.attach(c, day, stream, True)
    assert c.acquired.attention.recall is None


@pytest.mark.parametrize("condition", ["off", "quiet", "closed", "task"])
def test_reading_does_not_require_speaking(condition):
    c = demo()
    if condition == "quiet":
        c.floor_action = "quiet"
    elif condition == "closed":
        c.open = False
    elif condition == "task":
        c.simulation = object()
    item = proposal(c)
    assert not item.attach(c, DAY, live(), condition != "off")
    a = c.acquired.attention
    assert a.recall == PROOF and a.candidate is None
    reader = c.system.learning
    for q, t, should_read in (
        (Q, 4, True),
        (replace(Q, act="kind"), 4, False),
        (replace(Q, subject=B), 4, False),
        (Q, 6, False),
    ):
        res = reader.answer(c.acquired.memory, q, q.day, recall=a.recall, turn=t)
        assert (res.evidence == "recalled") == should_read
    assert reader.answer(c.acquired.memory, Q, Q.day, "effort", recall=a.recall).evidence == "unknown"
    assert (
        reader.answer(c.acquired.memory, Q, Q.day, recall=replace(PROOF, sources=(2, 1))).evidence
        == "unknown"
    )
    clear_recall(c, forget=True)
    assert c.acquired.attention.recall is None


def test_index_is_state_local_and_rebuilds_for_replacement():
    c = demo()
    m = c.acquired.memory
    index = m.index
    assert index is m.index
    assert fetch(m.archive, (), A, index=index) == (m.archive, True)
    changed = replace(m, archive=m.archive[1:])
    assert changed.index is not index
    assert fetch(changed.archive, (), A, index=changed.index) == ((), True)
    with pytest.raises(TypeError):
        index.archived[A] = ()


def test_heterogeneous_graph_permutation_equivariance_and_padding():
    net = Reinstater()
    (x, links, valid), _ = study(torch.Generator().manual_seed(87), 4, 13)
    y = net(x, links, valid)
    order = torch.randperm(x.shape[1])
    z = net(x[:, order], links[:, order][:, :, order], valid[:, order])
    torch.testing.assert_close(y[:, :, order], z)
    torch.testing.assert_close(net(x, links, valid, 2), y[:, :2])
    y.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
