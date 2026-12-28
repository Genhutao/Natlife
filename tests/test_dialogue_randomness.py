"""Asynchronous thought and state-dependent surface variation contracts."""
import asyncio
from datetime import date
from types import SimpleNamespace

from natlife.attention_stream import Stream
from natlife.definition_dialogue import follow as definition_follow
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
    forbidden = ("安静", "好奇", "坦诚", "可靠", "善良", "勇敢", "蛋挞")
    for variant in range(4):
        first = repair(None, original, 1, variant)
        assert first is not None and first.details["event"] == "hypothetical_self"
        assert first.details["action"] == "clarify"
        assert first.details["answered"] is False
        assert first.details["fixed_persona"] is False
        assert "假设" in first.text and "成为" in first.text
        assert all(word not in first.text for word in forbidden)
        assert first.state and first.state.kind == "self_human"

        follow = repair(first.state, "尝试拆解理解一下呢？", 2, variant)
        assert follow is not None and follow.details["event"] == "repair"
        assert follow.details["answered"] is False
        assert follow.details["fixed_persona"] is False
        assert ("假设" in follow.text or "假如" in follow.text)
        assert "设想" in follow.text
        assert all(word not in follow.text for word in forbidden)
        assert follow.sources == (1,) and follow.state is None


def test_definition_followup_keeps_topic_instead_of_falling_into_food():
    first = definition("你知道游戏是什么吗？", 0, 1)
    assert first is not None and first.state and first.state.topic == "游戏"
    follow = definition_follow(first.state, "那尝试用一句话说明。", 2, 0)
    assert follow is not None and follow.details["event"] == "definition_follow"
    assert follow.details["object"] == "游戏" and follow.sources == (1,)
    assert "游戏" in follow.text and "蛋挞" not in follow.text
    assert any(word in follow.text for word in ("不知道", "没有把握", "缺少"))
    assert definition_follow(first.state, "那尝试用一句话说明。", 5, 0) is None


def test_definition_head_does_not_hijack_personal_habit_questions():
    assert definition("我最常吃的是什么？", 0, 2) is None
    assert definition("我最喜欢的是什么？", 0, 1) is None
    assert definition("你最擅长的是什么？", 0, 0) is None
    assert definition("什么是游戏？", 0, 0) is not None


def test_habit_request_maps_natural_synonyms_to_structured_fields():
    from natlife.occasion_dialogue import habit_request

    assert habit_request("我最常吃的是什么？") == "food"
    assert habit_request("我经常去哪里？") == "place"
    assert habit_request("我通常和谁一起去？") == "person"
    assert habit_request("我常做什么？") == "activity"
    assert habit_request("我最喜欢吃什么？") is None
    assert habit_request("我打算吃什么？") is None
