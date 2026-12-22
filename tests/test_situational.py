"""No checkpoint dependency. Exercise the write protocol and network separately."""

from dataclasses import replace
from random import Random

import pytest
import torch

from natlife.situational import (
    MAX_AGE,
    MAX_INPUT,
    MAX_RECORDS,
    MAX_SPAN,
    Observation,
    Situation,
    Situational,
    _extract,
)
from natlife.situational_audit import signature
from natlife.situational_augment import varied
from natlife.situational_contrast import flexible
from natlife.situational_eval import Target, check
from natlife.situational_lessons import sample
from natlife.situational_net import (
    ACTIONS,
    ROUTES,
    TAGS,
    SituationNet,
    candidates,
    linked,
)
from natlife.situational_train import batch, bindings


class AddressFixture:
    """Stub only used by storage tests. Never reads Chinese text."""

    def eval(self):
        return self

    def score(self, routes, features):
        route = ROUTES[int(routes[0].argmax())]
        col = {"focus": "focused", "named": "shared"}.get(route, route)
        return 30 * features[..., TAGS.index(col)] + 12 * features[..., TAGS.index("null")]


def obs(action, goal="", constraint="", route="focus", confidence=0.97):
    return Observation(action, route, goal, constraint, confidence, 0.87)


@pytest.fixture
def model():
    return Situational(AddressFixture())


def test_updates_retain_only_evidence_for_the_requested_field(model):
    s, stored = model.apply(None, obs("plan", "打扫花园"), 1, 12)
    assert stored.committed and stored.text == ""
    t, _ = model.apply(s, obs("limit", constraint="院门关了"), 2, 12)
    assert s.entries[0].limits == ()
    t, _ = model.apply(t, obs("add", constraint="吸尘器在修"), 3, 12)
    t, _ = model.apply(t, None, 4, 12)
    t, answer = model.apply(t, obs("ask_limit"), 5, 12)
    assert (answer.text, answer.sources) == ("院门关了、吸尘器在修", (1, 2, 3))
    assert answer.confidence == 0.87
    assert "打扫花园" not in str(answer.report())
    assert "院门" not in str(answer.report())
    t, _ = model.apply(t, obs("limit", constraint="邻居在睡觉"), 6, 12)
    t, answer = model.apply(t, obs("ask_both"), 7, 12)
    assert (answer.text, answer.sources) == ("打扫花园，邻居在睡觉", (1, 6))
    t, answer = model.apply(t, obs("ask_goal"), 8, 12)
    assert (answer.text, answer.sources) == ("打扫花园", (1,))
    t, removed = model.apply(t, obs("lift"), 9, 12)
    assert removed.text == "" and removed.committed and removed.cleared
    t, answer = model.apply(t, obs("ask_limit"), 10, 12)
    assert not answer.known and answer.cleared and answer.sources == (1, 9)
    assert answer.text == ""
    t, _ = model.apply(t, obs("limit", constraint="夜里不开门"), 11, 12)
    t, _ = model.apply(t, obs("revise", "修剪草坪"), 12, 12)
    t, answer = model.apply(t, obs("ask_both"), 13, 12)
    assert answer.goal == "修剪草坪" and not answer.known and answer.sources == (12,)
    assert answer.constraint == answer.text == ""


def test_parallel_tasks_and_ambiguous_reference(model):
    s, _ = model.apply(None, obs("plan", "重做蓝窗帘", "没有针线"), 1, 1)
    s, _ = model.apply(s, obs("plan", "购买绿窗帘", "价格高"), 2, 1)
    s, ambiguous = model.apply(s, obs("ask_limit", "窗帘", route="named"), 3, 1)
    assert ambiguous.text == "" and ambiguous.sources == ()
    assert s.focus == 2
    s, answer = model.apply(s, obs("ask_limit", "蓝窗帘", route="named"), 4, 1)
    assert answer.sources == (1,) and answer.text == "没有针线"
    assert s.focus == 1
    s, only = model.apply(s, obs("limit", "绿窗帘", "缺货", route="named"), 5, 1)
    assert only.sources == (2, 5)
    s, answer = model.apply(s, obs("ask_limit", route="first"), 6, 1)
    assert answer.text == "没有针线"
    s, answer = model.apply(s, obs("ask_limit", route="other"), 7, 1)
    assert answer.text == "缺货"
    s, cancelled = model.apply(s, obs("cancel", route="first"), 8, 1)
    assert cancelled.sources == (1, 8) and cancelled.text == ""
    s, answer = model.apply(s, obs("ask_goal", route="first"), 9, 1)
    assert not answer.known
    _, answer = model.apply(s, obs("ask_goal", route="second"), 10, 1)
    assert answer.text == "购买绿窗帘"


def test_empty_memory_missing_key_and_clock(model):
    s, absent = model.apply(None, obs("limit", constraint="晚了"), 1, 1)
    assert not s.entries and absent is None
    s, _ = model.apply(s, obs("plan", "看球赛", "太晒"), 2, 1)
    for ablation, query in [
        ("memory", obs("ask_limit")),
        ("focus", obs("ask_limit")),
        ("key", obs("ask_limit", "球赛", route="named")),
        ("", obs("ask_goal", "钥匙", route="named")),
    ]:
        _, answer = model.apply(s, query, 3, 1, without=ablation)
        assert answer.text == "" and not answer.known
    t, present = model.apply(s, obs("ask_limit"), 2 + MAX_AGE, 1)
    assert present.known
    _, expired = model.apply(t, obs("ask_limit"), 3 + MAX_AGE, 1)
    assert not expired.known
    t, tomorrow = model.apply(s, obs("ask_limit"), 3, 2)
    assert not tomorrow.known and not t.entries
    with pytest.raises(ValueError):
        t.advance(3, 2)
    with pytest.raises(ValueError):
        t.advance(4, 1)


def test_bounded_entries_and_provenance(model):
    s = Situation()
    for i in range(1, MAX_RECORDS + 2):
        s, _ = model.apply(s, obs("plan", str(i)), i, 1)
    assert [t.index for t in s.entries] == list(range(2, MAX_RECORDS + 2))
    start = s.turn
    for i in range(1, 4):
        s, _ = model.apply(s, obs("add", constraint=str(i)), start + i, 1)
    s, ans = model.apply(s, obs("ask_limit"), start + 4, 1)
    assert ans.sources == (start, start + 2, start + 3)
    assert ans.text == "2、3"
    wrong = Target("test", "ask_limit", ans.goal, ans.constraint, (start,))
    assert check(ans, wrong)["exact"] == 1 and check(ans, wrong)["strict"] == 0
    assert check(ans, replace(wrong, turns=ans.sources))["strict"] == 1


def test_invalid_or_uncertain_writes_do_not_update_state(model):
    for event in [
        obs("plan", "任务", confidence=0.3),
        obs("plan", "任务", confidence=float("nan")),
        obs("plan"),
        obs("fake", "任务"),
        obs("plan", "a" * (MAX_SPAN + 1)),
        obs("limit", "错误的目标", "限制"),
        obs("cancel", constraint="错误的限制"),
        obs("ask_limit", route="named"),
        obs("plan", "甲", route="first"),
        replace(obs("plan", "任务"), span_confidence=0.1),
    ]:
        state, ret = model.apply(None, event, 1, 1)
        assert not state.entries and ret is None
    assert model.parse(["", "a" * (MAX_INPUT + 1)]) == [None, None]


def test_coordinates_and_lexical_features():
    assert _extract("甲a乙", [1, 1, 2, 3]) == ("甲", "a乙")
    assert _extract("甲a乙", [0, 0, 3, 3]) == ("", "乙")
    for wrong in [[1, 2, 2, 3], [3, 2, 0, 0], [0, 3, 0, 0], [4, 4, 0, 0]]:
        assert _extract("甲a乙", wrong) is None
    assert _extract("a" * (MAX_SPAN + 1), [1, MAX_SPAN + 1, 0, 0]) is None
    assert linked("", "词语") == (0.0,) * 5
    assert linked("局部", "包括局部")[3:] == (1.0, 1.0)
    assert linked("局部", "局语部")[3:] == (0.5, 0.0)
    with pytest.raises(ValueError):
        candidates([(i, str(i)) for i in range(MAX_RECORDS + 1)], 0, "")
    assert signature("Ａ BＣ。") == signature("abc")


def test_heads_and_addresses_receive_gradient():
    nthreads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(72)
            net = SituationNet()
            net.emb.requires_grad_(False)
            r = Random(937)
            seq = [gen(r) for gen in (sample, varied, flexible) * 4]
            x, _ = batch(seq)
            routes, memory, target = bindings(r, len(seq))
            a, b, p = net(x)
            assert a.shape == (len(seq), len(ACTIONS))
            assert b.shape == (len(seq), len(ROUTES))
            assert p.shape == (len(seq), 4, x.shape[1] + 1)
            scores = net.score(routes, memory)
            assert scores.shape == (len(seq), MAX_RECORDS + 1)
            assert scores[memory[..., 0] == 0].lt(-1e3).all()
            loss = (
                a.square().mean()
                + b.square().mean()
                + p[:, :, 0].square().mean()
                + torch.nn.functional.cross_entropy(scores, target)
            )
            loss.backward()
            for param in (net.decision.weight, net.address[0].weight, net.pool.weight, net.null.weight):
                assert (
                    param.grad is not None
                    and torch.isfinite(param.grad).all()
                    and param.grad.abs().sum() > 0
                )
    finally:
        torch.set_num_threads(nthreads)
