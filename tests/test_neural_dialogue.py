from datetime import date, timedelta

import pytest
import torch

from natlife.concept_train import ROOT
from natlife.dialogue_state import SIGNALS, Deliberation, N, attribution
from natlife.neural_dialogue import Conversation, NeuralDialogue

DAY = date(2029, 10, 17)


@pytest.fixture(scope="module")
def model():
    for name in ("resonance", "mind", "speech", "mixture", "voice", "contrast", "cue"):
        if not (ROOT / "adapters" / f"n1_{name}.pt").exists():
            pytest.skip("local N1 weights unavailable")
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        yield NeuralDialogue.load("n1_resonance")
    finally:
        torch.set_num_threads(threads)


def test_provenance_is_exact_linear_decomposition():
    torch.manual_seed(113)
    p = Deliberation()
    state = p.start()
    rows = []
    trace = None
    for k in ("cat", "lonely", "advice", "idle", "role_exit"):
        obs = torch.nn.functional.one_hot(torch.tensor([SIGNALS.index(k)]), N).float()
        rows.append(obs)
        decision = p(obs, state)
        trace = attribution(trace, decision)
        state = decision.mind
        torch.testing.assert_close(trace @ torch.stack(rows, 1), state.traces)
    assert attribution(trace, decision, limit=3).shape[-1] == 3


def test_feedback_is_counterfactual_not_a_second_turn(model):
    c = Conversation(model)
    c.step("我今天中午跟阿秋一起吃了香菇面。", DAY)
    assert c.calendar.state.count == 1
    c.step(None, DAY)
    previous = c.state.traces.clone()
    fixed, result = c.correct(1, "sad")
    assert result["corrected"] and result["turn"] == 1 and result["mood"] == "sad"
    assert result["source"] == 1 and result["adapted"] > 0
    assert fixed.calendar.state is None and c.calendar.state is not None
    assert fixed.steps == (1,) and fixed.latest is None
    restored = fixed.rollback(1)
    assert restored.ticks == 1 and restored.adaptation.rank == 0
    assert torch.equal(restored.state.traces, previous)
    row = restored.step("昨天中午我吃了什么？", DAY + timedelta(days=1))
    assert row["source"] == 1 and "香菇面" in row["text"]
    assert c.turn == 1
    with pytest.raises(ValueError):
        restored.correct(1, "angry")
    with pytest.raises(ValueError):
        fixed.rollback(2)


def test_branch_does_not_commit_its_own_actions(model):
    c = Conversation(model)
    c.step("我有点失落", DAY)
    fork = c.branch()
    r = fork.step(None, DAY)
    assert r["move"] == "reflect" and r["source"] == 1
    assert c.ticks == 0 and fork.ticks == 1
    assert c.step("先别打扰我", DAY)["move"] == "listen"
    assert c.step(None, DAY)["text"] == ""
    assert fork.step(None, DAY)["move"] == "wait"
    assert c.steps == (1, 2, None)


def test_long_provenance_and_short_focus(model):
    c = Conversation(model)
    c.step("可以扮演咏汐嘛", DAY)
    for _ in range(260):
        c.step(None, DAY)
    answer = c.step("你叫什么名字？", DAY)
    assert len(c.steps) == c.history.size(-1) == 256
    assert answer["source"] is None
    assert answer["turn"] == 2
    assert c.adaptation.parameters == 0


def test_turn_aware_style_and_concept_read(model):
    c = Conversation(model)
    c.step("我把照片放在箱子。", DAY)
    c.step("你好", DAY)
    c.step("箱子在书房。", DAY)
    r = c.step("照片在哪个房间？", DAY)
    assert r["source"] == 3 and "书房" in r["text"]
    c.step("请你扮演一只小猫。", DAY)
    assert c.step("你喜欢我吗？", DAY)["role"] == "cat"
    assert c.step("！", DAY)["role"] == "cat"
    assert c.step("没让你回来呀", DAY)["role"] == "cat"
    assert c.step("别演了", DAY)["role"] == "none"
