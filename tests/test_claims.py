"""Evidence identity and causality checks; trained weights optional in a public checkout."""

from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")
from natlife.claims import Claim
from natlife.claims_dynamics import Evidence, Judgment, judge, signals
from natlife.claims_runtime import LIMIT, Claims, Ledger, decide, unique
from natlife.concept_train import ROOT

KEY = ("individual", "贯云", "birthday")


def test_turn_day_bounds_and_branch():
    row = Evidence(KEY, "三号", "statement", 3, 44)
    old = Ledger((row,), KEY, 3, 3, 44)
    assert old.live(4, 44).focus == KEY
    assert not old.live(7, 44).focus
    assert old.live(3 + LIMIT, 44).rows == (row,)
    assert not old.live(4 + LIMIT, 44).rows
    assert not old.live(4, 45).rows
    assert not old.live(3, 44).rows
    assert old == Ledger((row,), KEY, 3, 3, 44)
    assert unique([row, replace(row, turn=7, antecedents=(3, 5))]) == (3, 5, 7)


def test_time_arrow_and_separate_objects():
    mode, same, later = signals(torch.tensor([[0, 1, 3]]), torch.tensor([[2, 1, 2]]))
    assert same[0, 0, 2] == same[0, 2, 0] == 1 and same[0, 0, 1] == 0
    assert later.tolist() == [[[0, 1, 1], [0, 0, 1], [0, 0, 0]]]
    e = Evidence(KEY, "初六", "verified", 2, 50)
    with pytest.raises(ValueError):
        judge(None, [e, replace(e, turn=1)])
    with pytest.raises(ValueError):
        judge(None, [e, replace(e, key=("user", "", "birthday"))])


def test_no_promotion_by_repeating_or_by_invalid_type():
    r = Evidence(KEY, "十一号", "report", 1, 45, speaker="小牧")
    rows = [replace(r, turn=i) for i in range(1, 21)]
    q = Claim("ask", "birthday", "individual", "贯云")
    intent, support, _, known, conflict = decide(
        q, None, rows, [Judgment(e, "hearsay", 1) for e in rows]
    )
    assert not known and not conflict and intent == "named_rumor"
    assert unique(support) == tuple(range(1, 21))
    assert not decide(q, None, rows, [Judgment(e, "established", 1) for e in rows])[3]


def test_dual_evidence_and_contradiction():
    q = Claim("basis", "birthday", "individual", "贯云")
    e = Evidence(KEY, "八号", "conditional", 1, 30)
    f = Evidence(KEY, "十号", "verified", 2, 30)
    r = decide(q, None, (e, f), [Judgment(e, "hypothetical", 1), Judgment(f, "established", 1)])
    assert r[0] == "context" and r[3] and not r[4]
    assert set(unique(r[1])) == {1, 2}
    assert r[2]["V"] == "十号" and r[2]["W"] == "八号"
    g = replace(e, mode="statement", turn=3)
    r = decide(q, None, (f, g), [Judgment(f, "established", 1), Judgment(g, "attributed", 1)])
    assert not r[3] and r[4] and r[0] == "conflict"


@pytest.mark.skipif(
    not all(
        (ROOT / "adapters" / (name + ".pt")).exists()
        for name in ("n1_claims_v3", "n1_commitments", "n1_claims_voice")
    ),
    reason="local language weights required",
)
def test_trained_recall_in_branch():
    net = Claims.load("n1_claims_v3")
    unknown, q = net.step(None, "我没告诉过你陆遥的生日，你知道吗？", 1, 43)
    assert q and not q.known and not unknown.rows
    trace, g = net.step(unknown, "假如陆遥的生日是十二月六号，那我就织条围巾。只是设想。", 2, 43)
    assert g and not g.known and g.status == "hypothesis"
    updated, v = net.step(trace, "我已经核实过了，陆遥的生日是10月1号。", 3, 43)
    assert v and v.known and v.sources == (3,)
    phrase = "陆遥的生日是哪一天？"
    for history, withheld in [(trace, ""), (updated, "memory"), (None, "")]:
        _, result = net.step(history, phrase, 4, 43, without=withheld)
        assert result and not result.known and "10月1号" not in result.text
    following, k = net.step(updated, phrase, 4, 43)
    assert k and k.known and "10月1号" in k.text and k.sources == (3,)
    _, alt = net.step(following, "之前我假设的是什么？", 5, 43)
    assert alt and "十二月六号" in alt.text and alt.sources == (2,)
    assert len(trace.rows) == 1 and len(updated.rows) == 2
    removed, msg = net.step(following, "我收回之前说的陆遥的生日。", 5, 43)
    assert msg and msg.status == "removed"
    _, empty = net.step(removed, phrase, 6, 43)
    assert empty and not empty.known and "10月1号" not in empty.text
    assert empty.sources == (5,) and len(updated.rows) == 2
