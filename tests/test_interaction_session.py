"""A volunteered or interpreted opinion must not masquerade as task completion."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from natlife.concept_train import ROOT
from natlife.interaction_memory import Interaction
from natlife.interaction_session import READER, Feedback
from natlife.quantity_machine import Machine
from natlife.request_session import Tasks


@pytest.fixture(scope="module")
def system():
    if not (ROOT / "adapters" / (READER + ".pt")).exists():
        pytest.skip("requires local N1 teaching runs")
    torch.set_num_threads(1)
    return SimpleNamespace(tasks=Tasks.load(Machine.load()), interaction=Feedback.load())


def subject(system):
    return SimpleNamespace(
        simulation=None,
        suspended=None,
        delayed=None,
        floor_action="pass",
        turn=1,
        request_record=None,
        disposition=None,
        active_role="cat",
        motive_state=None,
        live_flow=None,
        _origin=lambda k: 1,
        system=system,
        interaction_memory=None,
        interaction_review=None,
    )


def ask(c, q="19+21是多少", day=1, t=10):
    p = c.system.tasks.propose(c, q, day, 1, now=t)
    assert p
    c.request_record = p.record
    c.disposition = p.disposition
    c.turn += 1
    c.interaction_review = None
    return p


def tell(c, text, day=1, now=11):
    with patch(
        "natlife.request_session.execute", side_effect=AssertionError("evaluation cannot calculate")
    ):
        p = c.system.interaction.propose(c, text, day, 1, now=now)
    if p:
        c.disposition = p.disposition
        c.interaction_memory = p.memory
        c.interaction_review = p.revision
        c.turn += 1
    return p


def test_ineligible_speech_has_no_personal_gradient(system):
    c = subject(system)
    assert tell(c, "我就喜欢你逗逗我再算") is None
    ask(c)
    for phrase in (
        "我喜欢草莓",
        "我喜欢你这么直接拒绝",
        "我喜欢你这么直接地说爱我",
        "我不是让你改风格",
        "我没说过我喜欢你卖关子",
        "我喜欢你这么认真听我说",
        "你以为我喜欢开玩笑吗",
        "我喜欢不喜欢你跟我开玩笑",
        "她跟我说她喜欢你逗她",
        "我要你复述：我更喜欢你开玩笑",
    ):
        assert tell(c, phrase) is None, phrase
    for d, t in ((1, 610), (1, 9), (2, 20)):
        assert tell(c, "我喜欢你这么直接回答", d, t) is None
    assert c.interaction_memory is None
    c.turn += 1
    assert tell(c, "我喜欢你这么直接回答") is None


def test_volunteered_speech_is_not_the_answer_being_rated(system):
    c = subject(system)
    ask(c)
    c.live_flow = SimpleNamespace(sends=1)
    before = c.disposition
    p = tell(c, "我喜欢你刚才回答的方式")
    assert p.operation["angle"] == "unsure"
    assert p.disposition == before and not p.operation["observed"]
    assert not p.memory.columns and p.sources == (3,)


def test_result_or_recall_is_not_feedback(system):
    c = subject(system)
    ask(c)
    for t in (
        "你刚才求出的数我不喜欢",
        "改口前我是什么心情来着？",
        "还是给我结果吧",
        "你还记得我排除了哪个原因吗？",
        "我希望你明天直接来接我",
        "我喜欢听你说你最喜欢开玩笑",
    ):
        assert tell(c, t) is None, t


def test_different_target_corrected_and_undone(system):
    c = subject(system)
    ask(c)
    mismatch = tell(c, "我喜欢你刚才那样逗我")
    assert mismatch.operation["angle"] == "mismatch" and not mismatch.memory.columns
    ask(c, t=15)
    original = c.disposition
    a = tell(c, "我喜欢你这么直接回答", now=16)
    assert a.operation["observed"] and a.memory.columns[0].vote == -1
    revised = tell(c, "说错了，我比较喜欢你卖关子", now=17)
    assert revised.sources == (4, 5, 6)
    assert revised.memory.columns[0].vote == 1
    assert revised.memory.columns[0].sources == (4, 6)
    gone = tell(c, "把刚才那条反馈撤了吧", now=18)
    assert not gone.memory.columns and c.disposition == original
    assert tell(c, "把刚才那条反馈撤了吧", now=19) is None


def test_counterfactual_choices_and_verified_follow_up(system):
    c = subject(system)
    for d in (1, 2, 3):
        assert ask(c, day=d).operation["verified"]
        p = tell(c, "我更喜欢你调皮一点", d)
        assert p.operation["observed"] and p.sources == (d * 2, d * 2 + 1)
    syn = system.interaction.synapses
    c.interaction_memory = c.interaction_memory.consolidate(syn, 4)
    assert c.interaction_memory.columns[0].vote is None
    empty = subject(system)
    empty.turn = c.turn
    state = c.interaction_memory.packed()
    state[0][1].zero_()
    empty.interaction_memory = Interaction.unpack(state, 4, c.turn)
    q = "72+19是多少"
    direct = ask(empty, q, 4, 15)
    with patch("natlife.request_session.execute", side_effect=AssertionError("no calculation")):
        play = ask(c, q, 4, 15)
        assert play.record.program == direct.record.program
        assert play.record.result is None and direct.record.result == 91
        assert play.operation["experience"]["changed"]
        assert set(range(2, 8)) <= set(play.sources)
        assert not set(range(2, 8)).intersection(direct.sources)
        assert ask(c, "为什么不算", 4, 16).operation["action"] == "why"
    explicit = ask(c, "现在认真算", 4, 17)
    assert explicit.operation["executed"] and explicit.record.result == 91
    with patch("natlife.request_session.execute", side_effect=AssertionError("already verified")):
        repeated = ask(c, "现在直接计算", 4, 18)
        assert repeated.operation["verified"] and not repeated.operation["executed"]
        assert repeated.record.result == 91
        assert system.tasks.propose(c, "现在直接计算", 5, 1, now=19) is None


def test_temporary_critique_does_not_consolidate(system):
    c = subject(system)
    ask(c)
    report = tell(c, "这次我希望你俏皮点")
    assert report.operation["temporary"] and not report.memory.columns
    assert c.disposition.source == 3
    ask(c, day=2)
    p = tell(c, "我不太喜欢你直奔答案", day=2)
    assert not p.operation["observed"] and not p.memory.columns
    assert p.operation["angle"] == "less_direct"


def test_single_date_feedback_cannot_become_habit(system):
    c = subject(system)
    for i in range(5):
        ask(c, f"{30 + i}+6是多少", 1, 20 * i + 10)
        tell(c, "我更喜欢你调皮一点", 1, 20 * i + 11)
    m = c.interaction_memory
    assert m.read(system.interaction.synapses, "cat", 2).days == 1
    assert m.read(system.interaction.synapses, "cat", 2).choice == "unknown"
    assert m.read(system.interaction.synapses, "none", 2).days == 0
