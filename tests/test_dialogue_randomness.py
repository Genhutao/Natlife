"""Asynchronous thought and state-dependent surface variation contracts."""
import asyncio
from datetime import date
from types import SimpleNamespace

from natlife.attention_stream import Stream
from natlife.definition_dialogue import propose as definition
from natlife.dialogue_repair import propose as repair
from natlife.attention_stream import freeze
from natlife.preference_dialogue import propose as preference
from natlife.growth_session import Acquired
from natlife.initiative_runtime import InitiatedConversation


def fixed(action):
    return lambda *_: SimpleNamespace(action=action)


def conversation():
    return SimpleNamespace(
        acquired=Acquired(), affect_trace=None, turn=0, drive=None,
        active_role="none", cue=None, concepts=SimpleNamespace(state=None),
        open=True, simulation=None,
    )


def test_definition_is_not_a_preference_question():
    reading = definition("你知道游戏是什么吗？", 0)
    assert reading is not None
    assert reading.details["event"] == "definition"
    assert reading.details["object"] == "游戏"
    assert "爱好" in reading.text


def test_preference_statement_records_and_varies_by_conversation_variant():
    state = Acquired()
    first = preference(state, "我喜欢吃锅贴。", 10, 1, 0)
    second = preference(state, "我喜欢吃锅贴。", 10, 1, 1)
    assert first is not None and second is not None
    assert first.state.preferences == (("吃锅贴", True, 10, 1),)
    assert first.text != second.text
    recalled = preference(first.state, "我喜欢吃什么？", 10, 2, 2)
    assert recalled is not None and "吃锅贴" in recalled.text and recalled.sources == (1,)


def test_variation_seed_changes_surface_choice_but_zero_stays_deterministic():
    first = object.__new__(InitiatedConversation)
    second = object.__new__(InitiatedConversation)
    first.speech_seed, second.speech_seed = 0, 2
    assert first.seeded_variant(0) == 0 and second.seeded_variant(0) == 2


def test_accept_does_not_force_observation_on_same_reply():
    async def run():
        sent = []
        lane = Stream(None, None, lambda *args: sent.append(args), tempo=fixed("rest"), composer=object())
        c = conversation()
        day = date.today()
        lane.reset(c, day)
        c.turn = 1
        result = await lane.accept(c, day, dict(tick=1, text="", ended=True))
        assert result is None and sent == [] and lane.wake.is_set()
    asyncio.run(run())


def test_self_hypothetical_then_repair_uses_prior_utterance():
    original = "如果你变成人类你会想成为什么样"
    first = repair(None, original, 1, 0)
    assert first is not None and first.details["event"] == "hypothetical_self"
    assert first.state and first.state.kind == "self_human"
    follow = repair(first.state, "尝试拆解理解一下呢？", 2, 1)
    assert follow is not None and follow.details["event"] == "repair"
    assert "变成人类" in follow.text and "人格" in follow.text and "蛋挞" not in follow.text
    assert follow.sources == (1,) and follow.state is None
