"""Causal checks for supervision and physical feedback, independent of model accuracy."""

from random import Random

import pytest
import torch

from natlife.action_lessons import (
    CONTRASTS,
    INPUTS,
    OUTPUTS,
    RESERVED,
    annotate,
    batch,
    pair,
    sample,
)
from natlife.action_world import DEVICES, MOODS, Sensor, World, tasks


def labels(episode, t=-1):
    return {k: values[i] for (k, values), i in zip(OUTPUTS.items(), episode.y[t], strict=True)}


def test_physical_state_charge_accounting_and_independent_forks():
    w = World(("fan",))
    initial = w.snapshot()
    (before,) = w.perform("inspect", "fan")
    assert (before.actor, before.value, before.resource) == ("none", "none", "ready")
    lost = w.perform("start", "fan", actor="other", receipt=False)
    assert lost == (Sensor("attempt", "fan", "other"),)
    assert w.complete("fan") and not w.device("fan").verified
    (record,) = w.perform("inspect", "fan")
    assert (record.actor, record.value, record.resource) == ("other", "ran", "empty")
    assert w.device("fan").verified
    _, blocked = w.perform("start", "fan")
    assert blocked == Sensor("receipt", "fan", value="blocked")
    assert not w.complete("fan") and not w.device("fan").verified
    assert (w.device("fan").attempts, w.device("fan").cycles) == (2, 1)
    w.perform("refill", "fan")
    w.perform("refill", "fan")
    (refreshed,) = w.perform("inspect", "fan")
    assert (refreshed.actor, refreshed.value, refreshed.resource) == ("self", "blocked", "ready")
    w.perform("start", "fan")
    assert w.complete("fan") and w.device("fan").cycles == 2 and not w.device("fan").charged
    assert w.device("lamp").attempts == 0
    restored = World.from_snapshot(initial)
    assert restored.device("fan").attempts == 0 and restored.device("fan").charged
    assert restored.perform("none", "none") == () and restored.snapshot() == initial
    with pytest.raises(ValueError):
        restored.perform("start", "none")
    with pytest.raises(ValueError):
        restored.perform("start", "lamp", actor="none")
    assert restored.snapshot() == initial


def test_hidden_completion_is_not_observable_until_inspected():
    a, b = World(("pump",)), World()
    prefix = [Sensor("goal", "pump")]
    for w in (a, b):
        observation = w.perform("start", "pump", receipt=False)
        assert observation == (Sensor("attempt", "pump", "self"),)
    assert a.complete("pump") and not b.complete("pump")
    prefix += list(observation) + [Sensor("idle", delay=2)]
    before = annotate(prefix)
    assert labels(before, 0)["status"] == "planned" and labels(before, 0)["owner"] == "none"
    assert labels(before)["status"] == "unknown" and labels(before)["owner"] == "self"
    assert labels(before)["action"] == "inspect"
    for w, status, action, mood in (
        (a, "success", "none", "relieved"),
        (b, "failure", "refill", "anxious"),
    ):
        replayed = annotate(prefix + list(w.perform("inspect", "pump")))
        assert replayed.y[:-1] == before.y and replayed.sources[:-1] == before.sources
        assert labels(replayed)["status"] == status
        assert labels(replayed)["action"] == action and labels(replayed)["mood"] == mood


def test_conflicting_ownership_is_resolved_by_the_device_record():
    w = World(("lamp", "radio"))
    events = [
        Sensor("goal", "lamp"),
        *w.perform("start", "lamp", actor="other"),
        *w.perform("start", "radio"),
        Sensor("claim", "lamp", "self", "ran"),
        Sensor("idle", delay=2),
        *w.perform("inspect", "lamp"),
    ]
    ep = annotate(events)
    assert labels(ep, 4)["owner"] == "other" and labels(ep, 4)["status"] == "success"
    assert ep.sources[4][:2] == (1, 2)
    assert labels(ep, 6)["owner"] == "unknown" and labels(ep, 6)["status"] == "conflict"
    assert labels(ep, 6)["action"] == "inspect" and ep.sources[6][:2] == (5, 5)
    assert labels(ep)["owner"] == "other" and labels(ep)["status"] == "success"
    assert ep.sources[-1][:2] == (7, 7) and labels(ep)["mode"] == "wait"
    assert w.device("lamp").cycles == 1


def test_disputed_result_does_not_authorize_repeating_the_cycle():
    w = World(("radio",))
    events = [
        Sensor("goal", "radio"),
        *w.perform("start", "radio"),
        Sensor("claim", "radio", "self", "blocked"),
        Sensor("review"),
    ]
    current = labels(annotate(events))
    assert (current["status"], current["action"]) == ("conflict", "inspect")
    events += w.perform("inspect", "radio")
    assert labels(annotate(events))["mode"] == "wait"
    assert w.device("radio").cycles == 1
    alone = annotate([Sensor("goal", "radio"), Sensor("claim", "radio", "self", "ran")])
    assert labels(alone)["status"] == "unknown" and labels(alone)["owner"] == "unknown"


def test_mood_expires_by_elapsed_ticks_and_others_do_not_overwrite_it():
    events = [
        Sensor("goal", "lamp", resource="ready"),
        Sensor("feeling", mood="sad"),
        Sensor("feeling", actor="other", mood="happy", delay=4),
        Sensor("chatter", "radio", delay=2),
        Sensor("idle", delay=1),
        Sensor("review"),
        Sensor("idle", delay=1),
        Sensor("cancel"),
        Sensor("idle"),
    ]
    ep = annotate(events)
    assert labels(ep, 4)["mood"] == "sad" and ep.sources[4][2] == 1
    assert (labels(ep, 4)["mode"], labels(ep, 4)["action"]) == ("think", "none")
    assert (labels(ep, 5)["mode"], labels(ep, 5)["action"]) == ("both", "start")
    assert labels(ep, 6)["mood"] == "neutral" and ep.sources[6][2] == -1
    assert labels(ep, 6)["mode"] == "act" and labels(ep, 6)["status"] == "planned"
    assert labels(ep)["focus"] == "none" and labels(ep)["action"] == "none"


def test_combinations_are_disjoint_even_when_switching_goals():
    rng = Random(2793)
    seen = [set(), set()]
    for heldout in (False, True):
        for _ in range(420):
            episode = sample(rng, heldout=heldout)
            events = episode.sensors()
            goals = [e.object for e in events if e.event == "goal"]
            feelings = [e.mood for e in events if e.event == "feeling" and e.actor != "other"]
            assert goals
            for goal, mood in zip(goals, feelings, strict=True):
                assert (mood in RESERVED[goal]) == heldout
                seen[heldout].add((goal, mood))
            assert annotate(events, episode.case) == episode
            for t, pointers in enumerate(episode.sources):
                assert all(-1 <= i <= t for i in pointers)
    assert seen[0].isdisjoint(seen[1])
    assert seen[0] | seen[1] == {(goal, mood) for goal in DEVICES for mood in MOODS}


def test_single_field_counterfactuals_with_identical_idle_queries():
    rng = Random(2794)
    for contrast in CONTRASTS:
        for heldout in (False, True):
            for length in (6, 16, 48):
                a, b = pair(rng, length=length, heldout=heldout, contrast=contrast)
                assert len(a.x) == len(b.x) == length
                assert a.x[-1] == b.x[-1] and Sensor.decode(a.x[-1]).event == "idle"
                changed = [
                    t
                    for t, (u, v) in enumerate(zip(a.x, b.x, strict=True))
                    for i, j in zip(u, v, strict=True)
                    if i != j
                ]
                assert len(changed) == 1 and a.y[-1] != b.y[-1]
                t = changed[0]
                assert a.y[:t] == b.y[:t] and a.sources[:t] == b.sources[:t]
                assert a.case == b.case == contrast


def test_tensor_shapes_and_reproducibility():
    x, y, sources = batch(Random(77), 40, length=13)
    assert x.shape == (40, 13, len(INPUTS))
    assert y.shape == sources.shape == (40, 13, len(OUTPUTS))
    assert x.dtype == y.dtype == sources.dtype == torch.long
    for a, b in zip((x, y, sources), batch(Random(77), 40, length=13), strict=True):
        assert torch.equal(a, b)
    for tensor, groups in ((x, INPUTS), (y, OUTPUTS)):
        for i, choices in enumerate(groups.values()):
            assert tensor[..., i].min() >= 0 and tensor[..., i].max() < len(choices)
    assert (sources <= torch.arange(13)[None, :, None]).all()
    assert sources.min() >= -1


def test_closed_loop_initial_states_are_isolated_and_include_indistinguishable_attempts():
    cases = {t.case: t for t in tasks()}
    assert len(cases) == len(tasks()) >= 12
    a, b = cases["lost_receipt"], cases["missing_charge"]
    assert a.initial == b.initial and a.target == b.target
    assert a.world().complete(a.target) and not b.world().complete(b.target)
    for task in cases.values():
        assert all(isinstance(e, Sensor) for e in task.initial)
        assert task.world().snapshot() == task.snapshot
        assert not task.world().device(task.target).verified
        branch = task.world()
        branch.perform("inspect", task.target)
        assert branch.device(task.target).verified
        assert task.world().snapshot() == task.snapshot
