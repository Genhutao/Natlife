"""Check cue ownership, source lineage and transaction boundaries independent of a web session."""

from itertools import product
from random import Random
from types import SimpleNamespace

import pytest

from natlife.concept_train import ROOT
from natlife.role_goal_diverse import sample
from natlife.role_goal_model import FIELDS, OBSTACLE, ROLES
from natlife.role_goal_plan import AIM, CAST, MOTION, Planner
from natlife.role_goal_runtime import LIMIT, WINDOW, Cue, Motives, State
from natlife.role_goal_teach import phrase, simulate


def test_data_alignment_and_group_balance():
    r = Random(81874)
    seen = set()
    for _ in range(2000):
        row = sample(r)
        assert len(row.bounds) == 2 * len(FIELDS)
        active = set()
        for a, b in zip(row.bounds[::2], row.bounds[1::2], strict=True):
            if a or b:
                assert 0 < a <= b <= len(row.text)
                assert not active.intersection(range(a, b + 1))
                active.update(range(a, b + 1))
        assert (row.obstacle != "none") == bool(row.bounds[2])
        if row.intent == "scene":
            assert row.bounds[0] and row.bounds[2]
        if row.intent == "pass":
            assert not active
        seen.add(row.obstacle)
    assert seen == set(OBSTACLE)


def test_sparse_codes_keep_literal_names():
    for name in ("GOP", "图😺纸", "楼里的三维地图", "Ο", "蓝伞，阿梨"):
        cue = Cue.copy(name, 2)
        assert cue.value() == name
        assert cue.turn == 2 and isinstance(cue.ids, tuple)

    def decoder(line):
        return SimpleNamespace(spell=lambda _: line)

    fake = SimpleNamespace(voices=[decoder("P，"), decoder("G"), decoder("O")])
    plan = ("blocked", "sad", "ask", "guide", "deliberate")
    assert Planner.utter(fake, "cat", plan, "OP", "PP", "GO", 1) == "GO，OPPP"
    fake.voices[2] = decoder("OO")
    assert Planner.utter(fake, "cat", plan, "OP", "PP", "GO", 1) is None


def test_short_focus_lifetime_and_ownership():
    state = State("cat", 123, 5)
    assert state.valid("cat", 123, 5 + WINDOW)
    assert not state.valid("cat", 123, 6 + WINDOW)
    assert not state.valid("cat", 123, 5)
    assert not state.valid("knight", 123, 6)
    assert not state.valid("cat", 124, 6)
    brain = Motives(None, None)
    assert brain.step(state, "", 6, 123, "none") == (None, None)
    assert brain.step(state, "长" * (LIMIT + 1), 6, 123, "cat") == (state, None)
    assert brain.step(state, "", 6, 123, "named") == (None, None)


def test_unreliable_or_incomplete_frames_cannot_spoil_the_old_scene():
    state = State("cat", 123, 3, goal=Cue.copy("去救人", 3), obj=Cue.copy("南门", 3), obstacle="locked")
    brain = Motives(None, None)
    for event in (
        ("scene", "dark", "none", ("不明",), 0.9),
        ("scene", "dark", "none", ("回家", "", ""), 0.9),
        ("scene", "dark", "none", ("回家", "巷口", ""), 0.2),
        ("pass", "none", "none", ("", "", ""), 0.99),
        ("cast", "none", "none", ("", "", "名" * 17), 0.99),
        ("next", "none", "none", ("有歧义", "", ""), 0.99),
    ):
        assert brain.apply(state, event, 4, 123, "cat") == (state, None)
    assert brain.apply(state, ("stop", "none", "none", ("", "", ""), 0.96), 4, 123, "cat") == (
        None,
        None,
    )
    half, reply = brain.apply(
        None, ("alter", "none", "none", ("等一位船工", "", ""), 0.99), 4, 123, "cat"
    )
    assert half.goal.value() == "等一位船工" and reply is None


def test_unstable_followup_cannot_commit_an_agreement():
    state = State(
        "knight", 433, 3, goal=Cue.copy("打听消息", 2), obj=Cue.copy("山门", 3), obstacle="locked"
    )

    def local_reader(lines):
        return [("grant", "none", "none", ("", "", ""), 0.74) for _ in lines]

    reader = SimpleNamespace(parse=local_reader, stable=lambda *_: False)
    assert Motives(reader, None).step(state, "要是我愿意呢？", 4, 433, "knight") == (state, None)


def test_copy_arity_in_every_grammar_factor():
    for index, space in enumerate((CAST, AIM, MOTION)):
        for features in product(*space):
            line = phrase(index, features)
            assert len(line) < 48
            assert line.count("G") == int(index == 1 and features[0] != "silent")
            assert line.count("P") == int(index == 0 and features[2] == "present")
            assert line.count("O") == int(index == 2 and features[0] != "none")


def test_planning_changes_with_the_same_obstacle_and_different_history():
    for obstacle in OBSTACLE[1:]:
        ask = simulate("help", "blocked", "uneasy", "none", obstacle, "present")
        deny = simulate("deny", "blocked", ask[1], "none", obstacle, "present")
        retry = simulate("next", deny[0], deny[1], "none", obstacle, "present")
        grant = simulate("grant", retry[0], retry[1], "none", obstacle, "present")
        proceed = simulate("next", grant[0], grant[1], "none", obstacle, "present")
        assert ask[4] == "urgent" and ask[3] != deny[3] and deny[1] == "sad"
        assert retry[3] == deny[3] and retry[4] == "deliberate"
        assert grant[:3] == ("free", "relief", "accept")
        assert proceed[:4] == ("moving", "relief", "advance", "none")
        assert simulate("next", "idle", "none", "none", obstacle, "absent")[2] == "silent"


def test_active_checkpoint_preserves_true_source_turns():
    import inspect

    weights = [p.default for p in inspect.signature(Motives.load).parameters.values()]
    if any(not (ROOT / "adapters" / (name + ".pt")).is_file() for name in weights):
        pytest.skip("local scene checkpoints not installed")
    brain = Motives.load()
    scenes = [
        ("cast", "none", "none", ("", "", "绣娘"), 0.96),
        ("scene", "locked", "uneasy", ("去给鹿群找草料", "篱笆门", ""), 0.97),
        ("deny", "none", "none", ("", "", ""), 0.98),
        ("next", "none", "none", ("", "", ""), 0.95),
        ("grant", "none", "none", ("", "", ""), 0.97),
        ("next", "none", "none", ("", "", ""), 0.98),
    ]
    for role in ROLES:
        state = None
        records = []
        for turn, event in enumerate(scenes, 1):
            state, answer = brain.apply(state, event, turn, 123, role)
            records.append(answer)
        assert records[0] is None
        assert (
            records[1].sources == (1, 2) and records[1].action == "open" and records[1].pace == "urgent"
        )
        assert records[2].action == "other_gate" and records[2].state.mood == "sad"
        assert records[3].sources == (1, 2, 3, 4) and records[3].action == "other_gate"
        assert records[4].sources == (1, 2, 5) and records[4].action == "none"
        assert records[5].state.phase == "moving" and records[5].sources == (1, 2, 5, 6)
        for response in records[1:]:
            assert "绣娘" in response.text and "去给鹿群找草料" in response.text
            assert response.report()["goal_source"] == 2
