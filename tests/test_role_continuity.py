"""State boundaries, branch provenance and optional local checkpoint checks."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from natlife.role_continuity import Continuity, RoleState
from natlife.role_goal_runtime import Cue, State

CHECKPOINTS = Path(__file__).resolve().parents[1] / "natlife" / "adapters"


def cue(intent, goal="", obj="", peer="", block="none", p=1.0):
    return intent, block, "none", (goal, obj, peer), p


def scene():
    return RoleState(
        "knight",
        21,
        2,
        goal=Cue.copy("接应邮车", 2),
        peer=Cue.copy("老兵", 1),
        obstacle="locked",
        obj=Cue.copy("东门", 2),
        phase="blocked",
    )


@pytest.fixture(
    scope="module",
    params=(
        "role_continuity_avg50",
        "role_continuity_motion",
        "role_continuity_travel",
        "role_continuity_revisions",
        "role_continuity_joint75",
    ),
)
def brain(request):
    if not all(
        (CHECKPOINTS / (name + ".pt")).exists() for name in (request.param, "n1_role_goal_policy")
    ):
        pytest.skip("local continuation checkpoints not installed")
    return Continuity.load(request.param)


@pytest.mark.parametrize(
    ("intent", "expected"),
    [("line", "role_keep"), ("stop", "role_exit"), ("deny", None), ("pass", None)],
)
def test_signal_requires_live_same_actor_and_complete_read(intent, expected):
    prior = scene()
    stub = SimpleNamespace(parse=lambda _: [cue(intent)])
    body = Continuity(stub, None)
    assert body.signal(prior, "演出", 3, 21, "knight") == expected
    for when, day, role in [(3, 21, "cat"), (3, 22, "knight"), (2, 21, "knight"), (11, 21, "knight")]:
        assert body.signal(prior, "演出", when, day, role) is None
    assert body.signal(None, "演出", 3, 21, "knight") is None
    assert body.signal(prior, "", 3, 21, "knight") is None
    stub.parse = lambda _: [cue(intent, peer="老兵")]
    assert body.signal(prior, "演出", 3, 21, "knight") is None
    stub.parse = lambda _: [cue(intent, p=0.71)]
    assert body.signal(prior, "演出", 3, 21, "knight") is None


def test_guesses_and_malformed_edits_are_non_mutating():
    prior = scene()
    body = Continuity(None, None)
    for e in (
        cue("redirect"),
        cue("redirect", "找信使", "窗", block="locked"),
        cue("if_deny", "去山里"),
        cue("if_grant", p=0.2),
        cue("pass"),
        cue("redirect", "猫" * 37),
        ("if_deny", "none", "none", (), 1),
    ):
        state, reply = body.apply(prior, e, 3, 21, "knight")
        assert state is prior and reply is None
    for intent in ("if_deny", "if_grant", "resume", "line", "next", "purpose", "redirect"):
        assert body.apply(None, cue(intent), 3, 21, "knight") == (None, None)


def test_conditional_denial_does_not_forge_a_real_refusal(brain):
    prior = scene()
    branch, reply = brain.apply(prior, cue("if_deny"), 3, 21, "knight")
    assert (branch.phase, branch.mood, branch.decision_turn) == ("blocked", "none", 0)
    assert reply.action == "other_gate" and reply.sources == (1, 2, 3)
    assert reply.report()["hypothetical_source"] == 3 and reply.report()["decision_source"] == 0
    kept, line = brain.apply(branch, cue("line"), 4, 21, "knight")
    assert line.action == "other_gate" and line.sources == (1, 2, 3, 4)
    assert kept.possibility == "if_deny" and not kept.decision_turn
    actual, reply = brain.apply(kept, cue("resume"), 5, 21, "knight")
    assert not actual.possibility and not actual.decision_turn
    assert reply.action == "open" and reply.sources == (1, 2, 5)
    assert not prior.possibility and prior.updated == 2


def test_complementary_branch_preserves_actual_decline_and_decision_source(brain):
    prior, _ = brain.apply(scene(), cue("deny"), 3, 21, "knight")
    branch, speech = brain.apply(prior, cue("if_grant"), 4, 21, "knight")
    assert branch.phase == "declined" and branch.decision_turn == 3
    assert speech.action == "none" and speech.report()["hypothetical"] == "if_grant"
    resumed, reply = brain.apply(branch, cue("resume"), 5, 21, "knight")
    assert reply.action == "other_gate" and reply.sources == (1, 2, 3, 5)
    assert resumed.decision_turn == 3 and not resumed.possibility
    changed, grant = brain.apply(branch, cue("grant"), 5, 21, "knight")
    assert changed.phase == "free" and changed.decision_turn == 5
    assert grant.sources == (1, 2, 5) and not changed.possibility


def test_obstacle_scope_and_new_participant(brain):
    prior, _ = brain.apply(scene(), cue("deny"), 3, 21, "knight")
    changed, _ = brain.apply(prior, cue("cast", peer="新兵"), 4, 21, "knight")
    assert changed.peer.value() == "新兵" and changed.phase == "blocked"
    assert not changed.decision_turn and not changed.mood_turn
    detached, line = brain.apply(prior, cue("redirect", goal="赶去酒馆"), 4, 21, "knight")
    assert not detached.obj.ids and not detached.decision_turn and not detached.mood_turn
    assert line.sources == (1, 4) and "东门" not in line.text and "接应邮车" not in line.text
    moved, line = brain.apply(detached, cue("next"), 5, 21, "knight")
    assert line.action == "none" and line.sources == (1, 4, 5)
    restored, line = brain.apply(moved, cue("alter", obj="地道", block="dark"), 6, 21, "knight")
    assert not restored.detached and line.action == "illuminate" and line.sources == (1, 4, 6)
    assert "地道" in line.text and "赶去酒馆" in line.text and "东门" not in line.text
    assert brain.apply(restored, cue("stop"), 7, 21, "knight") == (None, None)


def test_expiration_and_old_state_compatibility(brain):
    state = scene()
    legacy = State(**{k: v for k, v in vars(state).items() if k in State.__dataclass_fields__})
    state, reply = brain.apply(legacy, cue("if_deny"), 3, 21, "knight")
    assert reply.action == "other_gate" and isinstance(state, RoleState)
    assert brain.step(state, "继续演", 12, 21, "knight") == (None, None)
    assert brain.step(state, "继续演", 4, 22, "knight") == (None, None)
    assert brain.step(state, "继续演", 4, 21, "none") == (None, None)
    no_goal = replace(state, goal=Cue())
    assert brain.apply(no_goal, cue("line"), 4, 21, "knight") == (no_goal, None)


def test_motion_head_spellings_do_not_treat_facilities_as_rivers():
    if not all(
        (CHECKPOINTS / (name + ".pt")).exists()
        for name in ("role_continuity_motion", "n1_role_goal_policy")
    ):
        pytest.skip("new action head not installed")
    model = Continuity.load("role_continuity_motion")
    for obj in ("栖霞渡口", "廊桥", "山脚下的轮船", "木筏"):
        for action, speech in (("cross", "ask"), ("seek_bridge", "adapt")):
            for n in range(3):
                phrase = model.plan.utter(
                    "named", ("blocked", "none", speech, action, "normal"), "护送师傅", obj, "船工", n
                )
                assert phrase and "船工" in phrase and "护送师傅" in phrase and obj in phrase
                assert not any(s in phrase for s in (f"坐船过{obj}", f"渡过{obj}", f"能过{obj}的桥"))
