"""Check recall, slow learning, revision and actual disk boundaries separately."""

import io
from dataclasses import replace
from datetime import date
from types import SimpleNamespace

import pytest
import torch

from natlife.growth_session import Acquired
from natlife.occasion_aspect import ASPECT
from natlife.occasion_bank import OccasionBank, supplement_food
from natlife.occasion_dialogue import compound_answer, hear
from natlife.occasion_habits import distill
from natlife.occasion_model import Reading
from natlife.occasion_pivot import Pivot
from natlife.occasion_state import dump, load
from natlife.online_correction import Adaptation
from natlife.profile_store import Profiles, install, pack


@pytest.fixture(scope="module")
def net():
    prior = torch.get_num_threads()
    torch.set_num_threads(1)
    model = OccasionBank.load(ASPECT)
    model.pivot = Pivot.load()
    yield model
    torch.set_num_threads(prior)


def item(
    action="record", food="芸豆卷", place="岭南", ago=-1, target="none", peer="杜清", period=2, weather=1
):
    return Reading(action, target, ago, period, weather, (peer, place, food, "", ""), 0.995, ())


def write(net, dates=(0, 2, 4), food="芸豆卷", *, retell=False):
    state = None
    for i, offset in enumerate(dates, 1):
        state, out = net.step(
            state, None, 80 + offset, i, parsed=item(food=food, ago=offset if retell else 0)
        )
        assert out.status == "record"
    return state


def ask(net, state, day=84, habit=True, **kwargs):
    query = item("habit" if habit else "query", "", "", -1 if habit else 0, "food")
    return net.step(state, None, day, state.turn + 1, parsed=query, **kwargs)[1]


@pytest.mark.parametrize(
    "dates,retell", [((0,), False), ((0, 0, 0, 0, 0), False), ((0, 1, 2), False), ((0, 2, 4), True)]
)
def test_one_day_or_restatement_does_not_become_a_habit(net, dates, retell):
    data = write(net, dates, retell=retell)
    assert not data.habits
    assert ask(net, data).status == "missing"
    if retell:
        assert len(data.rows) == 1 and data.rows[0].happened == 80 and data.rows[0].told == 84


def test_event_habit_and_forgetting_are_separable(net):
    s = write(net)
    fresh = ask(net, s, habit=False)
    assert fresh.value == "芸豆卷" and fresh.sources == (3,)
    later = ask(net, s, 108)
    assert later.value == "芸豆卷" and later.sources == (1, 2, 3)
    assert ask(net, s, 108, False).status == "missing"
    assert ask(net, s, 984).status == "missing"
    assert ask(net, replace(s, rows=(), postings=None)).value == "芸豆卷"
    assert ask(net, replace(s, rows=(), postings=None), habit=False).status == "missing"
    assert ask(net, replace(s, habits=())).status == "missing"
    swapped = write(net, food="鲜肉粽")
    transplant = replace(s, habits=swapped.habits)
    assert ask(net, transplant).value == "鲜肉粽"
    assert ask(net, transplant, habit=False).value == "芸豆卷"
    pattern = next(x for x in s.habits if x.field == "food")
    assert distill(net.imprint, "food", pattern.direction, pattern.support, reset=True) is None
    before = s.count()
    for i in range(4, 40):
        s, _ = net.step(s, None, 84, i, parsed=item("habit", "", "", -1, "food"))
    assert s.count() == before and ask(net, s).sources == (1, 2, 3)


def test_correction_invalidates_learning_without_mutating_a_branch(net):
    s = write(net)
    changed, out = net.step(
        s, None, 84, 4, parsed=item("amend", "红薯粉", "", -1, peer="", period=0, weather=0)
    )
    assert out.displaced == (3,)
    assert ask(net, changed).status == "missing"
    exact = ask(net, changed, habit=False)
    assert (exact.value, exact.sources, exact.displaced) == ("红薯粉", (3, 4), (3,))
    assert ask(net, s).value == "芸豆卷"
    assert ask(net, s, habit=False).value == "芸豆卷"


def test_masking_only_the_address_recovers_with_a_different_cue(net):
    data = write(net)
    single = ask(net, data, habit=False, mode="single", mask=("day",))
    adaptive = ask(net, data, habit=False, mask=("day",))
    assert single.probes == ("day",) and single.status != "answer"
    assert adaptive.value == "芸豆卷" and adaptive.discovered >= 2 and adaptive.visits[0] == 0
    assert len(set(adaptive.probes[: adaptive.discovered])) >= 2
    no_route = ask(net, data, habit=False, mask=("day", "person", "period", "weather"))
    assert no_route.status == "missing"
    early = ask(net, data, habit=False, budget=1, mask=("day",))
    assert early.status == "budget" and not early.sources


def test_different_target_follows_the_verified_event_then_expires(net):
    d = None
    for n, text in enumerate(
        ("昨天中午我和阿航在白塔巷吃了凉粉。", "昨天中午我吃的什么？", "那次是跟谁一起吃的？"), 1
    ):
        d, answer = hear(net, d, text, 78560, n)
    assert "阿航" in answer.text and answer.sources == (1,)
    d, _ = hear(net, d, "换个题目", 78560, 4, available=False)
    d, answer = hear(net, d, "那次是跟谁一起吃的？", 78560, 5)
    assert answer is None
    with pytest.raises(ValueError):
        net.advance(d, 78559, 6)


def profile(model, s):
    return SimpleNamespace(
        turn=s.turn if s else 0,
        system=SimpleNamespace(occasions=model),
        diary=s,
        impressions=None,
        calendar=SimpleNamespace(state=None),
        cue=None,
        concepts=SimpleNamespace(state=None, turn=0),
        concept_sources=(),
        adaptation=Adaptation(torch.empty(0, 2), torch.empty(0, 3)),
        acquired=Acquired(),
    )


def test_real_profile_delete_and_reconnect(tmp_path, net):
    state = write(net)
    stamp = date.fromordinal(84)
    store = Profiles(tmp_path, "e1")
    try:
        who, _ = store.load("", profile(net, None), stamp)
        who = store.save(who, profile(net, state), stamp)
        candidate = profile(net, None)
        assert store.load(who.handle, candidate, stamp)[0] == who
        assert candidate.diary.previous == 0 and candidate.diary.focus is None
        assert ask(net, candidate.diary).value == "芸豆卷"
        assert ask(net, candidate.diary, habit=False).sources == (3,)
        assert candidate.diary.count() == state.count()
        store.remove(who)
        with pytest.raises(ValueError):
            store.load(who.handle, profile(net, None), stamp)
    finally:
        store.close()


def test_snapshot_excludes_questions_and_verifies_tensors_and_provenance(net):
    state = write(net)
    stamp = date.fromordinal(84)
    blob = pack(profile(net, state), stamp)
    assert "芸豆卷".encode("utf8") not in blob
    assert b"focus" not in blob
    data = torch.load(io.BytesIO(blob), weights_only=True, map_location="cpu")
    snapshot = data["diary"]
    for bad in (
        dict(day=85),
        dict(version=9),
        dict(basis=None),
        dict(turn=2),
        dict(keys=snapshot["keys"][1:]),
        dict(values=snapshot["values"] * float("nan")),
        dict(values=snapshot["values"] * 0),
    ):
        with pytest.raises(ValueError):
            load(net, dict(snapshot, **bad), 84, 3)
    with pytest.raises(ValueError):
        install(profile(None, None), blob, stamp)
    first = dump(net, state)
    meta = first["rows"][0]
    bad_cell = (*meta[3][0][:2], (5,), ())
    bad_row = (*meta[:3], (bad_cell, *meta[3][1:]), *meta[4:])
    first["rows"] = (bad_row, *first["rows"][1:])
    with pytest.raises(ValueError):
        load(net, first, 84, 3)


def test_missing_food_span_is_filled_only_for_a_committed_eating_event():
    base = Reading("record", "none", 1, 2, 0, ("小林", "河边", "", "", ""), 0.96, ())
    fixed = supplement_food(base, "昨天中午我和小林在河边吃面。")
    assert fixed.words[2] == "面"
    for text in ("我想吃面。", "她说他想吃锅贴。", "我喜欢吃锅贴。", "昨天中午我吃了什么？", "我没吃面。"):
        assert supplement_food(base, text) == base


def test_plain_food_phrase_is_recalled_by_same_day_and_period(net):
    state = None
    for turn, text in enumerate(("昨天中午我和小林在河边吃面。", "昨天中午我吃了什么？"), 1):
        state, answer = hear(net, state, text, 740406, turn)
    assert answer is not None and "面" in answer.text and answer.sources == (1,)


def test_high_impact_statement_is_recorded_before_affective_clarification(net):
    state, answer = hear(
        net, None, "今天我和小林彻底吵架到分手，心里非常难过。", 740406, 1
    )
    assert answer is not None and "小林" in answer.text and "吵架" in answer.text
    assert answer.sources == (1,) and len(state.rows) == 1 and state.rows[0].impact >= 0.92
    state, recalled = net.step(
        state, "之前小林发生了什么让我非常难过？", 740430, 2,
        threshold=0.55, mode="walk", budget=12,
    )
    assert recalled is not None and recalled.status == "answer"
    assert recalled.field == "activity" and recalled.value == "吵架" and recalled.sources == (1,)


def test_normal_lunch_fades_uncued_but_specific_clues_recover_after_24_days(net):
    state, first = hear(net, None, "今天中午我在车站和小林吃面。", 740406, 1)
    assert first is not None and state.rows
    _, uncued = hear(net, state, "我以前中午吃了什么？", 740430, 2)
    assert uncued is None or "面" not in uncued.text
    _, cued = hear(net, state, "我想想，线索是车站和小林，那次中午吃了什么？", 740430, 3)
    assert cued is not None and "面" in cued.text and cued.sources == (1,)


def test_compound_and_followup_queries_reuse_one_event(net):
    state, record = hear(net, None, "昨天下雨，我和小林在河边吃面。", 740406, 1)
    assert record is not None and state.rows
    query = "昨天下雨，我和小林在哪里吃了什么？"
    state, place = hear(net, state, query, 740406, 2)
    assert place is not None and place.details["field"] == "place" and place.sources == (1,)
    both = compound_answer(net, state, None, query, place)
    assert both is not None and "地点河边" in both.text and "食物面" in both.text
    assert both.sources == (1,) and both.details["multi_field"] is True

    _, food = hear(net, state, "那次我们吃的食物是什么？", 740406, 3)
    assert food is not None and "面" in food.text and food.sources == (1,)
    _, who = hear(net, state, "雨天和我一起吃饭的人是谁？", 740406, 4)
    assert who is not None and "小林" in who.text and who.sources == (1,)
