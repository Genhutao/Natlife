"""Causality, parallel previews, role continuity and real self/other feedback."""

from datetime import date
from random import Random

import pytest
import torch

from natlife.action_lessons import batch
from natlife.action_model import Agency, load_agency
from natlife.action_runtime import rollout
from natlife.action_world import tasks
from natlife.concept_train import ROOT
from natlife.initiative_model import Initiative
from natlife.initiative_runtime import InitiatedConversation, InitiativeSystem
from natlife.initiative_train import sample
from natlife.interactive_task import DeviceEpisode
from natlife.neural_dialogue import NeuralDialogue

DAY = date(2028, 2, 29)


@pytest.fixture(scope="module", autouse=True)
def threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def system():
    if not (ROOT / "adapters" / "n1_initiative_voice.pt").exists():
        pytest.skip("local speech weights unavailable")
    return InitiativeSystem.load(NeuralDialogue.load("n1_attentive", associative=True), devices=True)


def test_causal_queries_and_recurrent_state():
    m = Agency().eval()
    x, y, source = batch(Random(114), 8, 16, heldout=True)
    short = m(x[:, :5])
    long = m(x)
    for a, b in zip(short.answers, long.answers, strict=True):
        torch.testing.assert_close(a, b[:, :5])
    torch.testing.assert_close(short.evidence, long.evidence[:, :5, :, :6])
    assert (long.evidence[:, :5, :, 6:] < -1000).all()
    assert long.choices().shape == y.shape == source.shape
    policy = Initiative().eval()
    rng = Random(116)
    x = torch.tensor([sample(rng)[0] for _ in range(5)])
    a = policy(x)
    b = policy(x[:, 6:], policy(x[:, :6]).hidden)
    for k in ("say", "mode", "pace", "mix"):
        torch.testing.assert_close(getattr(a, k)[:, 6:], getattr(b, k))


def test_self_checked_completion_with_and_without_receipts():
    if not (ROOT / "adapters" / "n1_agency.pt").exists():
        pytest.skip("local action model unavailable")
    model = load_agency()
    for task in tasks():
        for receipts in (False, True):
            world = task.world()
            steps = rollout(model, task.initial, world, receipts=receipts)
            d = world.device(task.target)
            assert d.cycles == 1 and d.ran and d.verified
            result = steps[-1]["intent"]
            assert (
                result["owner"] == d.actor and result["status"] == "success" and result["mode"] == "wait"
            )
            for item in steps:
                if item["intent"]["mode"] == "both":
                    assert item["review"]["parallel"]


def test_preview_is_branch_local_and_an_interrupt_cancels_the_pending_speech(system):
    c = InitiatedConversation(system)
    first = c.step("给我讲个故事", DAY)
    assert first["activity"] == "both" and c.preview and not first["voluntary"]
    old = c.branch()
    add = c.step(None, DAY)
    assert add["used_preview"] and add["voluntary"] and add["sources"] == [1] and add["turn"] == 1
    assert c.step(None, DAY)["text"] == ""
    end = c.step(None, DAY)
    assert end["voluntary"] and end["text"] != add["text"]
    assert c.step(None, DAY)["activity"] == "wait"
    assert not old.step("先别打扰我", DAY)["used_preview"]
    assert all(not old.step(None, DAY)["outgoing"] for _ in range(6))
    assert not c.step("讲个小故事", DAY)["text"] == first["text"]


def test_undo_reverts_the_speculative_action(system):
    c = InitiatedConversation(system)
    c.step("给我讲个故事", DAY)
    edited, r = c.correct(1, "silence")
    assert r["signal"] == "silence" and not edited.step(None, DAY)["outgoing"]
    original = edited.rollback(1)
    assert original.step(None, DAY)["voluntary"]


def test_new_evidence_and_control_after_idle(system):
    c = InitiatedConversation(system)
    assert c.step("你也可以自己找话题", DAY)["intention"] == "offer"
    c.step("我今天午餐吃了苔菜饼。", DAY)
    additions = [c.step(None, DAY) for _ in range(4)]
    messages = [r for r in additions if r["voluntary"]]
    assert len(messages) == 2
    assert all("苔菜饼" in r["text"] and r["sources"] == [2] for r in messages)


def test_world_snapshot_outcomes_are_neither_shared_nor_overwritten(system):
    c = InitiatedConversation(system)
    c.simulation = DeviceEpisode("disputed_actor")
    before = c.simulation.world.snapshot()
    trial = c.branch()
    first = trial.step(None, DAY)
    assert c.simulation.world.snapshot() == before
    assert first["device"]["status"] == "conflict" and first["device"]["parallel"]
    final = trial.step(None, DAY)
    assert final["device"]["owner"] == "other" and final["device"]["finished"]
    assert final["voluntary"] and "收音机" in final["text"] and not final["sources"]
    assert trial.simulation is None and c.simulation is not None


def test_hypothetical_self_only_confirms_semantics(system):
    c = InitiatedConversation(system)
    c.speech_seed = 0
    first = c.step("如果你变成人类你会想成为什么样", DAY)
    assert first["style"] == "repair"
    assert first["operation"]["event"] == "hypothetical_self"
    assert first["operation"]["answered"] is False
    assert first["operation"]["fixed_persona"] is False
    assert "假设" in first["text"] and "成为" in first["text"]
    assert all(word not in first["text"] for word in ("安静", "好奇", "坦诚", "可靠"))

    follow = c.step("尝试拆解理解一下呢？", DAY)
    assert follow["style"] == "repair" and follow["sources"] == [1]
    assert follow["operation"]["answered"] is False
    assert follow["operation"]["fixed_persona"] is False
    assert "设想" in follow["text"]
    assert all(word not in follow["text"] for word in ("安静", "好奇", "坦诚", "可靠", "蛋挞"))


def test_recent_two_utterances_answer_link_without_writing(system):
    # The lightweight fixture's base model labels ordinary turns as named, so
    # seed the bounded two-turn buffer directly and test the real routing guard.
    c = InitiatedConversation(system)
    c.speech_seed = 0
    c.recent_utterances = ((1, "你为什么叫N1呀"), (2, "就是我想问你的名字的由来"))
    linked = c.step("你知道这两句话的联系嘛", DAY)
    assert linked["style"] == "utterance_link"
    assert linked["operation"]["event"] == "utterance_link"
    assert linked["operation"]["relation"] == "elaboration"
    assert linked["sources"] == [1, 2]
    assert linked["operation"]["answered"] is False and linked["operation"]["written"] is False
    assert linked["recorded"] is False
    assert "名字" in linked["text"] or "由来" in linked["text"]
    assert all(word not in linked["text"] for word in ("蛋挞", "我喜欢", "我偏爱"))


def test_comparison_question_is_understood_and_never_written_as_trait(system):
    c = InitiatedConversation(system)
    c.speech_seed = 0
    first = c.step("行星齿轮和开普勒轨道的异同", DAY)
    assert first["style"] == "comparison"
    assert first["operation"]["event"] == "comparison"
    assert first["operation"]["left"] == "行星齿轮"
    assert first["operation"]["right"] == "开普勒轨道"
    assert first["operation"]["answered"] is False and first["operation"]["written"] is False
    assert first["recorded"] is False and first.get("growth") is None
    assert "行星齿轮" in first["text"] and "开普勒轨道" in first["text"]
    assert all(word not in first["text"] for word in ("最喜欢", "蛋挞", "脾气", "性格"))

    follow = c.step("尝试拆解理解一下呢？", DAY)
    assert follow["style"] == "repair" and follow["sources"] == [1]
    assert follow["operation"]["prior"] == "comparison"
    assert "行星齿轮" in follow["text"] and "开普勒轨道" in follow["text"]
    assert follow["operation"]["answered"] is False and follow["operation"]["written"] is False


def test_condition_is_typed_without_occasion_or_growth_write(system):
    c = InitiatedConversation(system)
    c.speech_seed = 0
    first = c.step("如果明天不下雨，我就去公园。", DAY)
    assert first["style"] == "condition"
    assert first["operation"]["event"] == "condition" and first["operation"]["action"] == "store"
    assert first["operation"]["conditional"] and not first["operation"]["written"]
    assert first["recorded"] is False and not (first.get("growth") or {}).get("examples")
    alt = c.step("要是下雨呢？", DAY)
    assert alt["style"] == "condition" and alt["operation"]["action"] == "opposite_not_specified"
    assert alt["sources"] == [1] and alt["operation"]["inferred"] is None
    assert any(word in alt["text"] for word in ("没有说", "不能把", "缺一条", "不能推出"))
    assert alt["recorded"] is False
    certain = c.step("那明天一定去公园吗？", DAY)
    assert certain["style"] == "condition" and certain["operation"]["action"] == "conditional_not_certain"
    assert certain["sources"] == [1]
    assert any(word in certain["text"] for word in ("不一定", "不能答成一定", "只有前提", "不是“无论"))


def test_left_object_clue_survives_but_current_location_is_not_overclaimed(system):
    c = InitiatedConversation(system)
    c.speech_seed = 0
    c.step("我昨天跟阿澈去了图书馆，借了一本讲星星的书。", DAY)
    dropped = c.step("回家路上我把那本讲星星的书落在公交车上了。", DAY)
    assert dropped["style"] == "object_trace"
    assert dropped["operation"]["action"] == "remember_last_seen"
    assert dropped["operation"]["object"] == "讲星星的书" and dropped["operation"]["place"] == "公交车"
    assert dropped["recorded"] is False and not (dropped.get("growth") or {}).get("examples")
    query = c.step("那本书现在可能在哪儿？", DAY)
    assert query["style"] == "object_trace"
    assert query["operation"]["action"] == "recall_last_known" and query["sources"] == [2]
    assert query["operation"]["last_known"] == "公交车" and not query["operation"]["current_verified"]
    assert "最后" in query["text"] and query["recorded"] is False
    assert any(word in query["text"] for word in ("核实", "无法确认", "不能确认"))


def test_ordinary_role_speech_and_own_decision_to_resume(system):
    c = InitiatedConversation(system)
    c.step("请你扮演一只小猫。", DAY)
    c.step("喜欢我嘛喵", DAY)
    c.step("！", DAY)
    r = c.step("没让你回来呀", DAY)
    assert r["role"] == "cat" and r["source"] == 1
    c.step("不要再主动找我了", DAY)
    assert not c.step(None, DAY)["text"]
    c.step("现在想说就说", DAY)
    assert any(c.step(None, DAY)["voluntary"] for _ in range(3))


def test_self_desire_question_preempts_program_sketch(system):
    c = InitiatedConversation(system)
    c.speech_seed = 0
    result = c.step("你希望自己变聪明吗", DAY)
    assert result["style"] == "self_question"
    assert result["operation"]["event"] == "self_question"
    assert result["operation"]["category"] == "desire"
    assert result["operation"]["fixed_persona"] is False
    assert "聪明" in result["text"]


def test_recent_plan_survives_multi_turn_and_answers_ellipsis(system):
    c = InitiatedConversation(system)
    c.step("我今天中午吃了牛肉面，晚上打算喝粥。", DAY)
    answer = c.step("晚饭呢？", DAY)
    assert answer["style"] == "plan"
    assert answer["operation"]["event"] == "recent_plan"
    assert answer["sources"] == [1]
    assert "喝粥" in answer["text"]


def test_mistaken_occurrence_date_moves_row_and_old_date_stops_matching(system, monkeypatch):
    from natlife.occasion_link import load as load_episodes

    monkeypatch.setattr(system, "occasions", load_episodes(capacity=72, verify=True))
    c = InitiatedConversation(system)
    first = c.step("我昨天中午吃了牛肉面。", DAY)
    assert first["style"] == "occasion" and first["recorded"] is False
    old_rows = len(c.diary.rows)
    fixed = c.step("等等，我记混了，是上前天中午吃的，不是昨天。", DAY)
    assert fixed["style"] == "time_correction"
    assert fixed["operation"]["event"] == "event_time_correction"
    assert fixed["operation"]["action"] == "move_occurrence"
    assert fixed["operation"]["old_day"] == "昨天" and fixed["operation"]["new_day"] == "上前天"
    assert fixed["operation"]["old_removed"] is True and fixed["operation"]["duplicate_added"] is False
    assert fixed["operation"]["habits_replayed"] is True and fixed["sources"] == [1, 2]
    assert len(c.diary.rows) == old_rows
    moved = next(row for row in c.diary.rows if row.turn == 2)
    assert moved.happened == DAY.toordinal() - 3
    assert moved.get("food") is not None and system.occasions.decode(moved.get("food")) == "牛肉面"
    assert moved.get("period") is not None and system.occasions.decode(moved.get("period")) == "中午"

    old = c.step("那昨天中午我吃了什么？", DAY)
    assert "牛肉面" not in old["text"]
    recalled = c.step("那上前天中午我吃了什么？", DAY)
    assert "牛肉面" in recalled["text"], recalled


def test_explicit_event_correction_replaces_old_food_and_recalls_new(system, monkeypatch):
    from natlife.occasion_link import load as load_episodes

    monkeypatch.setattr(system, "occasions", load_episodes(capacity=72, verify=True))
    c = InitiatedConversation(system)
    c.step("我昨天吃了锅贴。", DAY)
    fixed = c.step("我昨天不是吃了锅贴，是吃了饺子。", DAY)
    assert fixed["style"] == "correction"
    assert fixed["operation"]["event"] == "event_correction"
    assert fixed["operation"]["negated"] == "锅贴"
    assert fixed["operation"]["corrected"] == "饺子"
    recalled = c.step("我昨天吃的什么？", DAY)
    assert "饺子" in recalled["text"]
    assert "锅贴" not in recalled["text"]


def test_nested_pronoun_enters_before_broad_discourse_heads(system):
    c = InitiatedConversation(system)
    first = c.step("小明说小红觉得小刚会迟到，他自己却没迟到。谁可能迟到？", DAY)
    assert first["style"] == "nested"
    assert first["operation"]["event"] == "nested_pronoun"
    assert first["operation"]["candidates"] == ["小明", "小刚"]
    follow = c.step("“他自己”可能指谁？", DAY)
    assert follow["style"] == "nested"
    assert follow["operation"]["action"] == "resolve_reference"
    assert follow["operation"]["resolved"] is False
    assert follow["sources"] == [1]


def test_ordered_instruction_is_understood_but_not_claimed_as_executed(system):
    c = InitiatedConversation(system)
    c.speech_seed = 0
    first = c.step("先把窗户关上，再把灯关掉，最后锁门。", DAY)
    assert first["style"] == "procedure" and first["operation"]["event"] == "procedure"
    assert first["operation"]["action"] == "store" and first["operation"]["count"] == 3
    assert first["operation"]["executed"] is False and first["operation"]["status"] == "unknown"
    assert first["recorded"] is False and not (first.get("growth") or {}).get("examples")
    last = c.step("哪件事最后做？", DAY)
    assert last["style"] == "procedure" and last["operation"]["step"] == "锁门"
    assert last["operation"]["order"] == 3 and last["sources"] == [1]
    assert last["operation"]["executed"] is False and last["recorded"] is False
    closed = c.step("窗户关了吗？", DAY)
    assert closed["style"] == "procedure"
    assert closed["operation"]["action"] == "requested_status_unknown"
    assert closed["operation"]["requested"] is True and closed["operation"]["executed"] is False
    opened = c.step("开窗了吗？", DAY)
    assert opened["operation"]["action"] == "opposite_status_unknown"
    assert opened["operation"]["executed"] is False and opened["sources"] == [1]


def test_volition_attribution_separates_requester_performer_and_actor_desire(system):
    c = InitiatedConversation(system)
    c.speech_seed = 0
    first = c.step("我想让阿澈帮我拿包，不是阿澈自己想拿包。", DAY)
    assert first["style"] == "volition" and first["operation"]["event"] == "volition"
    assert first["operation"]["action"] == "attribute_with_explicit_denial"
    assert first["operation"]["requester"] == "我" and first["operation"]["actor"] == "阿澈"
    assert first["operation"]["action_original"] == "拿包"
    assert first["operation"]["actor_own_desire"] is False and first["operation"]["executed"] is False
    assert first["recorded"] is False and not (first.get("growth") or {}).get("examples")
    holder = c.step("那是谁的意愿？", DAY)
    assert holder["style"] == "volition" and holder["operation"]["desire_holder"] == "我"
    assert holder["sources"] == [1] and holder["operation"]["actor"] == "阿澈"
    performer = c.step("谁来做拿包这个动作？", DAY)
    assert performer["operation"]["action"] == "resolve_performer"
    assert performer["operation"]["performer"] == "阿澈" and performer["operation"]["requester"] == "我"
    desire = c.step("阿澈自己愿意吗？", DAY)
    assert desire["operation"]["action"] == "actor_desire_explicit_exclusion"
    assert desire["operation"]["actor_own_desire"] is False and desire["sources"] == [1]

    plain = InitiatedConversation(system)
    request = plain.step("我想让小红帮我拿包。", DAY)
    assert request["style"] == "volition" and request["operation"]["actor_own_desire"] is None
    unknown = plain.step("小红自己愿意吗？", DAY)
    assert unknown["operation"]["action"] == "actor_desire_unknown"
    assert unknown["operation"]["actor_own_desire"] is None and unknown["operation"]["executed"] is False


def test_general_belief_report_preempts_literal_place_reader(system):
    c = InitiatedConversation(system)
    first = c.step("小红说小刚认为阿澈会把钥匙交给小雨。", DAY)
    assert first["style"] == "nested"
    assert first["operation"]["event"] == "nested_pronoun" and first["operation"]["action"] == "clarify"
    assert first["operation"]["reporter"] == "小红" and first["operation"]["holder"] == "小刚"
    assert first["operation"]["subject"] == "阿澈" and first["operation"]["observed"] is None
    assert first["recorded"] is False
    holder = c.step("谁认为钥匙会交给小雨？", DAY)
    assert holder["style"] == "nested" and holder["operation"]["action"] == "resolve_holder"
    assert holder["operation"]["holder"] == "小刚" and holder["sources"] == [1]
    witness = c.step("小刚真的看见钥匙交出去了吗？", DAY)
    assert witness["style"] == "nested" and witness["operation"]["action"] == "witness_unstated"
    assert witness["operation"]["observed"] is None and witness["sources"] == [1]


def test_natural_forget_clears_spaced_habit_and_all_sources(system, monkeypatch):
    from natlife.occasion_link import load as load_episodes

    monkeypatch.setattr(system, "occasions", load_episodes(capacity=72, verify=True))
    c = InitiatedConversation(system)
    c.step("我中午吃了牛肉面。", DAY)
    c.step("我中午吃了牛肉面。", date.fromordinal(DAY.toordinal() + 2))
    c.step("我中午吃了牛肉面。", date.fromordinal(DAY.toordinal() + 4))
    before = c.step("我最常吃的是什么？", date.fromordinal(DAY.toordinal() + 4))
    assert before["operation"]["habit"] is True
    forgotten = c.step("把牛肉面那几次都忘掉。", date.fromordinal(DAY.toordinal() + 4))
    assert forgotten["style"] == "forget"
    assert forgotten["operation"]["event"] == "forget"
    assert forgotten["operation"]["removed_rows"] == 3
    assert forgotten["operation"]["removed_habits"] >= 1
    after = c.step("我最常吃的是什么？", date.fromordinal(DAY.toordinal() + 4))
    assert after["operation"].get("habit") is not True
    assert "牛肉面" not in after["text"]
