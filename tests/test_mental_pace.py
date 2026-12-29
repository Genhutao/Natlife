"""Independent tests of the observation/speech boundary and of cue-free work."""

import asyncio
from dataclasses import replace
from datetime import date, timedelta
from types import SimpleNamespace

import pytest
import torch

from natlife.attention_stream import Item, Stream, freeze, reflect
from natlife.dialogue_web import Event, create_app
from natlife.growth_session import Acquired
from natlife.mental_pace import CHOICES, FIELDS, Pulse, Tempo, choose, observations
from natlife.mental_pace_train import tasks
from natlife.reverie import IdeaRead, Reverie


def conversation():
    return SimpleNamespace(
        acquired=Acquired(),
        affect_trace=None,
        turn=0,
        drive=None,
        active_role="none",
        cue=None,
        concepts=SimpleNamespace(state=None),
        open=True,
        simulation=None,
    )


def frame():
    return freeze(conversation(), date.today(), {})


def fixed(action):
    def run(x):
        logit = torch.zeros(len(x), len(CHOICES))
        logit[:, CHOICES.index(action)] = 3
        return logit, torch.tensor([0.5])

    return run


def test_user_control_independent_of_initiative():
    assert Event(action="attention", intensity="auto").enabled is None
    with pytest.raises(ValueError, match="autonomy"):
        create_app(autonomy="controller")
    with pytest.raises(ValueError):
        Event(action="auto", intensity="auto", enabled=False)


def test_empty_page_can_compose_without_fictitious_turn_or_memory():
    blank = frame()
    composer = SimpleNamespace(make=lambda mood, recent: "一只蜗牛梦见了风。")
    same, response, decision = reflect(
        None, blank, None, "auto", fixed("wander"), composer, Pulse(0, 0), 31
    )
    assert same is blank and decision.action == "wander"
    assert response["turn"] == 0 and not response["sources"] and response["details"] == {"fiction": True}
    assert response["summary"] == "一只蜗牛梦见了风。"
    assert blank.acquired == Acquired()
    # The foreground path must never fabricate an observation or wait on a composition.
    same, response, decision = reflect(
        None, blank, None, "auto", fixed("wander"), None, Pulse(0, 0), 31, True
    )
    assert same is blank and response is None and decision.action == "rest"


def test_compute_cost_and_recency_decay_separately():
    start = Pulse(0, 0)
    used = start.advance(10, "deep", "recollect")
    rested = used.advance(18, "rest", "quiet")
    assert rested.fatigue == pytest.approx(used.fatigue / 2)
    assert rested.quiet == 1
    state = start
    for i in range(25):
        state = state.advance(i, "wander", "wander", str(i))
    assert len(state.recent) == 12 and state.recent[-1] == "24"
    newer = state.input(26)
    assert newer.recent == state.recent and newer.changed == 26 and newer.wandered == 24
    ctx = replace(frame(), turn=4, agenda=(Item("recollect", step=3, unresolved=True, conflict=True),))
    a = dict(zip(FIELDS, observations(ctx, newer, 26), strict=True))
    b = dict(zip(FIELDS, observations(ctx, newer, 90), strict=True))
    assert a["unfinished"] and a["conflict"] and a["depth"] > 0.8
    assert a["pause"] < b["pause"] and a["recent"] > b["recent"]
    assert a["freshness"] < b["freshness"] and a["fatigue"] > b["fatigue"]
    unseen = observations(ctx, newer, 26)
    seen = observations(replace(ctx, seen=ctx.agenda), newer, 26)
    assert unseen[0] == seen[0] == 1
    assert seen[1] == unseen[1] == 0.2
    assert seen[2] == unseen[2] == 1 and seen[3] == unseen[3] == 1
    known = replace(frame(), turn=4, agenda=(Item("forecast", salience=0.6),))
    known_unseen = observations(known, newer, 26)
    known_seen = observations(replace(known, seen=known.agenda), newer, 26)
    assert known_seen[1] == pytest.approx(0.42 / 5.0) and known_seen[1] < known_unseen[1]


def test_background_agenda_does_not_exit_thought_after_first_look():
    resident = replace(frame(), turn=1, agenda=(Item("forecast", salience=0.6),))
    state = Pulse(10, 10)
    before = observations(resident, state, 12)
    after = observations(replace(resident, seen=resident.agenda), state, 12)
    assert before[0] == after[0] == 1
    assert 0 < after[1] < before[1]
    tempo = Tempo.load()
    choice = choose(tempo, replace(resident, seen=resident.agenda), state, 12, "auto")
    assert choice.action == "low" and choice.delay > 0
    difficult = replace(resident, agenda=(Item("focus", unresolved=True),))
    hard = choose(tempo, replace(difficult, seen=difficult.agenda), state, 12, "auto")
    assert hard.action == "deep" and hard.delay > 0


def test_setting_changes_computation_without_enabling_speech():
    ctx = replace(frame(), turn=1, agenda=(Item("association"),))
    state = Pulse(0, 0)
    assert choose(fixed("deep"), ctx, state, 1, "auto").action == "deep"
    assert choose(fixed("deep"), ctx, state, 1, "low").action == "low"
    assert choose(fixed("low"), ctx, state, 1, "deep").action == "deep"
    assert choose(fixed("deep"), frame(), state, 1, "auto").action == "rest"
    with pytest.raises(ValueError):
        choose(fixed("deep"), ctx, state, 1, "off")
    _, rewards, _ = tasks(torch.Generator().manual_seed(7017), 6000)
    assert set(rewards.argmax(1).tolist()) == set(range(len(CHOICES)))


def test_display_receipt_has_original_sources_and_expires():
    async def publish(*_):
        pass

    day = date.today()
    lane = Stream(None, None, publish, tempo=fixed("wander"), composer=object())
    c = conversation()
    lane.reset(c, day)
    public = dict(kind="wander", turn=0, summary="雾里有一颗星。", sources=[123])
    lane.record_public(lane.epoch, public)
    recent, sketch = lane.visible_idea(0, day)
    assert recent is sketch and sketch.fiction and sketch.sources == ()
    assert not IdeaRead(sketch, 1.0, True).sources
    assert lane.visible_idea(2, day) == (None, None)
    assert lane.visible_idea(0, day + timedelta(days=1)) == (None, None)
    assert lane.visible_idea(0, day, sketch.when + 121) == (None, None)
    assert lane.visible_idea(0, day, sketch.when - 1) == (None, None)
    lane.frame = replace(lane.frame, turn=1)
    lane.record_public(
        lane.epoch, dict(kind="association", turn=1, summary="物件在木箱里。", sources=[1])
    )
    fact, previous = lane.visible_idea(1, day)
    assert previous is sketch and not fact.fiction
    assert IdeaRead(fact, 1.0, False).sources == (1,)
    assert lane.visible_idea(2, day) == (fact, None)
    lane.set_level("off")
    assert lane.level == "low" and lane.visible_idea(1, day) == (fact, sketch)
    lane.set_level("auto")
    lane.reset(c, day)
    lane.record_public(lane.epoch - 1, public)
    assert lane.visible_idea(0, day) == (None, None)


def test_interrupt_at_send_does_not_reuse_unseen_draft():
    async def run():
        async def send(packet, epoch):
            lane.interrupt()

        lane = Stream(None, None, send, tempo=fixed("wander"), composer=object())
        lane.reset(conversation(), date.today())
        await lane.emit(lane.epoch, dict(kind="wander", turn=0, summary="假设", sources=[]))
        assert lane.visible_idea(0, date.today()) == (None, None)

    asyncio.run(run())


def test_device_equations_and_sample_rng_are_local():
    net = Reverie([["甲", "乙"], ["丙", "丁"], ["戊", "己"], ["庚", "辛"]]).eval()
    with torch.inference_mode():
        words = net.embed(torch.tensor([[0, 1, 3, 5], [0, 2, 4, 6]]))
        mood = net.mood(torch.tensor([0, 2]))
        reference, _ = net.cell(words, mood[None])
        torch.testing.assert_close(net.unroll(words, mood), reference)
        before = torch.random.get_rng_state()
        first = net.make("neutral", seed=951)
        assert net.make("neutral", seed=951) == first and len(first) == 4
        assert torch.equal(torch.random.get_rng_state(), before)


def test_after_conversation_cue_free_imagery_is_not_published():
    ctx = replace(frame(), turn=1)
    calls = []
    composer = SimpleNamespace(make=lambda mood, recent: calls.append((mood, recent)) or "海底书店")
    same, response, decision = reflect(
        None, ctx, None, "auto", fixed("wander"), composer, Pulse(0, 0), 31
    )
    assert same is ctx and not calls
    assert response["kind"] == "quiet"
    assert response["summary"] and "海底书店" not in response["summary"] and not response["sources"]
    assert decision.action == "rest" and response["depth"] in ("low", "normal", "deep")
    _, later, _ = reflect(None, ctx, None, "auto", fixed("wander"), composer, Pulse(0, 0, quiet=1), 39)
    assert later["summary"] != response["summary"] and not later["sources"]

def test_accept_updates_frame_without_emitting_coupled_thought():
    import asyncio
    from natlife.attention_stream import Stream

    async def exercise():
        lane = Stream(None, None, lambda *_: None, tempo=fixed("rest"), composer=object())
        conversation_state = conversation()
        day = date.today()
        lane.reset(conversation_state, day)
        conversation_state.turn = 1
        conversation_state.sequence = 1
        result = await lane.accept(conversation_state, day, dict(tick=1, text="", ended=True))
        assert result is None
        assert lane.frame.turn == 1 and lane.ready and lane.wake.is_set()

    asyncio.run(exercise())

def test_unresolved_focus_keeps_deep_priority_after_repeated_checks():
    ctx = replace(frame(), turn=1, agenda=(Item("focus", unresolved=True),))
    state = Pulse(0, 0)
    now = 0.0
    seen = ()
    for _ in range(14):
        current = replace(ctx, seen=seen)
        choice = choose(Tempo.load(), current, state, now, "auto")
        assert choice.action == "deep"
        state = state.advance(now + choice.delay, choice.action, "focus")
        now += choice.delay
        seen = (*seen, ctx.agenda[0])[-24:]
    known = replace(frame(), turn=1, agenda=(Item("forecast", salience=0.6),))
    revisited = replace(known, seen=known.agenda)
    after = choose(Tempo.load(), revisited, state, now, "auto")
    assert after.action in ("low", "normal", "rest", "wander")
