"""State integrity tests without checkpoints, GPU, user profiles or a server."""

import asyncio
from datetime import date
from types import SimpleNamespace

import pytest
import torch

from natlife.attention_budget import INPUTS, AttentionBudget
from natlife.attention_stream import FOCUS_NOTES, Stream, assess, freeze
from natlife.balanced_cues import partition
from natlife.binding import Binding, Witness
from natlife.cue_archive import Trace
from natlife.dialogue_web import Event
from natlife.experience_state import dump_experience, load_experience
from natlife.growth_memory import Experience, codes
from natlife.growth_session import Acquired
from natlife.imprint import Imprint
from natlife.incremental import advance
from natlife.mental_pace import Pulse, Tempo, choose


def test_partitions_remain_stable():
    a = {"train": [["type", "甲归类到乙。"]], "holdout": [["where", "甲放哪里？"]]}
    b = {
        "train": [["where", "甲放哪里?"], ["use", "甲用于乙"]],
        "holdout": [["type", "甲归类到乙"], ["trait", "甲的属性是乙"]],
    }
    out = partition(a, b)
    assert out["novel"] == [["trait", "甲的属性是乙"]]
    assert out["train"] == [["type", "甲归类到乙。"], ["use", "甲用于乙"]]
    assert out["original"] == a["holdout"]


def test_draft_persistence_and_disjoint_clocks():
    row = Binding(codes("玉叶"), 5, torch.eye(8, 64) / 3, (Witness(2, 1, 0.82),), False, 1)
    m = Experience(clock=1, drafts=(row,))
    packed = dump_experience(m)
    assert not packed["bindings"] and not packed["recent"]
    after = load_experience(packed)
    assert after.drafts[0].witnesses == row.witnesses
    torch.testing.assert_close(after.drafts[0].matrix, row.matrix)
    with pytest.raises(ValueError):
        load_experience(dict(packed, drafts=packed["drafts"] * 2))
    corrupted = dict(packed, drafts=[dict(packed["drafts"][0], matrix=torch.zeros(8, 64))])
    with pytest.raises(ValueError):
        load_experience(corrupted)


def test_draft_age_out_and_day_replay():
    k, v = codes("玉叶"), codes("墨绿")
    row = Binding(k, 5, torch.eye(8, 64) / 3, (Witness(2, 1, 0.82),), False, 1)
    m = Experience(clock=1, drafts=(row,))
    g = SimpleNamespace()
    later = advance(g, m, m, Trace(k, v, 0, 35, 0.8, 2), 1.0)
    assert later.drafts == () and later.clock == 2
    with pytest.raises(ValueError):
        advance(g, m, m, Trace(k, v, 0, 1, 0.8, 2), 1.0)


def test_update_is_local_differentiable_and_causal():
    m = Imprint()
    x = torch.tensor(0.6, requires_grad=True)
    w, _, _ = m(x, *[torch.tensor(float(v)) for v in (2, 1, 0.7, 0.94, 0, 2)])
    w.backward()
    assert 0 < w < 1 and x.grad is not None and x.grad.isfinite()
    before = torch.ones(8, 64) / 32
    z = before.clone()
    updated = m.update(before * 1.25, before, 1, 1, 0.5, 0.99, 0, 0)
    assert torch.equal(before, z)
    assert not torch.equal(before, updated) and not updated.requires_grad


def empty():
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


def test_scheduling_is_equivariant_and_does_not_fabricate_sources():
    model = AttentionBudget().eval()
    x = torch.rand(11, len(INPUTS))
    perm = torch.randperm(len(x))
    for a, b in zip(model(x), model(x[perm]), strict=True):
        torch.testing.assert_close(a[perm], b)
    ctx = freeze(empty(), date.today(), {})
    after, read = assess(model, ctx, None, "deep")
    assert after is ctx and read["kind"] == "quiet" and not read["sources"]


def test_communication_and_attention_are_separate():
    assert Event(action="attention", intensity="deep").enabled is None
    with pytest.raises(ValueError):
        Event(action="attention", enabled=True)
    with pytest.raises(ValueError):
        Event(action="auto", enabled=True, intensity="off")
    with pytest.raises(ValueError):
        Event(action="attention", intensity="unlimited")


def test_interrupted_read_never_emits():
    async def exercise():
        log = []

        async def send(packet, epoch):
            log.append(packet)

        lane = Stream(None, None, send)
        lane.reset(empty(), date.today())
        prior = lane.epoch
        lane.interrupt()
        await lane.emit(prior, dict(kind="verification", turn=1))
        assert log == []
        lane.set_level("deep")
        await lane.emit(prior, dict(kind="verification", turn=1))
        assert log == []
        await lane.emit(lane.epoch, dict(kind="verification", turn=1))
        assert log[-1]["type"] == "awareness"
        lane.reset(empty(), date.today())
        assert (lane.count, lane.checks) == (0, 0)

    asyncio.run(exercise())


def test_open_semantics_keep_resident_deep_thought_with_context():
    c = empty()
    c.turn = 1
    out = {
        "focus": {"topic": "definition", "evidence": "unknown"},
        "operation": {"event": "definition", "answered": False},
        "mood": "neutral",
    }
    frame = freeze(c, date.today(), out)
    focus = [item for item in frame.agenda if item.kind == "focus"]
    assert focus and focus[0].unresolved and frame.topic == "definition"
    choice = choose(Tempo.load(), frame, Pulse(0, 0), 12, "auto")
    assert choice.action == "deep" and choice.delay > 0

    policy = SimpleNamespace(decide=lambda rows: (0, 0.9, 0.9, 1))
    frame, first = assess(policy, frame, None, "deep")
    assert first["kind"] == "focus" and first["summary"] in FOCUS_NOTES["definition"]
    assert "定义" in first["summary"]
    frame, second = assess(policy, frame, None, "deep")
    assert second["kind"] == "focus" and second["summary"] in FOCUS_NOTES["definition"]
    assert second["summary"] != first["summary"]
    assert "短时关注点仍然有效" not in second["summary"]

def test_focus_progress_is_independent_of_the_seen_window():
    c = empty()
    c.turn = 1
    out = {
        "focus": {"topic": "hypothetical_self", "evidence": "unknown"},
        "operation": {"event": "hypothetical_self", "answered": False},
        "mood": "neutral",
    }
    current = freeze(c, date.today(), out)
    policy = SimpleNamespace(decide=lambda rows: (0, 0.9, 0.9, 1))
    stages, summaries = [], []
    for _ in range(30):
        current, event = assess(policy, current, None, "deep")
        stages.append(event["details"]["stage"])
        summaries.append(event["summary"])
    assert stages == list(range(30))
    assert len({item for item in summaries[:4]}) == 4
    assert len(set(summaries)) >= 12
    assert len(current.seen) == 24
    assert dict(current.progress)[current.agenda[0]] == 30
