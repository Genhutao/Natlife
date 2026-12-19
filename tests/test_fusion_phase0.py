"""Phase 0 regression tests for the host-side personal-continuity prototype.

These tests exercise the deterministic controller, storage, safety and prompt
assembly layer. They do not load the frozen model; the model trials live in
`python -m fusion.benchmark --frozen` and its JSON report.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from fusion import fixtures as fx
from fusion.anchor import AnchorScopeError, AnchorStore, AnchorVersionError
from fusion.controller import MODEL_MENU
from fusion.frozen import FrozenAdhara, PromptTooLongError
from fusion.state import project_situation, rebuild_state, restore_state
from fusion.working_set import ContextBudgetError, load_tokenizer, render_history_turns


@pytest.fixture(scope="session")
def tokenizer():
    return load_tokenizer()


@pytest.fixture
def make_env(tmp_path, tokenizer):
    envs = []

    def _make(fixture, name: str = ""):
        root = tmp_path / name if name else tmp_path
        env = fixture(root, tokenizer=tokenizer)
        envs.append(env)
        return env

    yield _make
    for env in envs:
        fx.close_env(env)


def test_main_seven_conditions(make_env):
    expected = {
        "row36": "A_resume", "outcome_unknown": "B_reconcile", "version_changed": "C_align",
        "revoked": "D_block", "ambiguous": "E_clarify", "done": "F_no_action",
        "late_receipt": "G_route_late",
    }
    for name, fixture in fx.MAIN_CONDITIONS.items():
        env = make_env(fixture, name)
        if env.get("late_receipt_pending"):
            fx.deliver_late_receipt(env)
        c = fx.controller_for(env)
        p = c.plan(env["request"], now=env["now"])
        assert p.action_id == expected[name], name
        assert p.checkpoint_meta["checkpoint_used"] is True, name
        assert p.working_set.required_tokens > 0
        assert p.working_set.input_tokens + p.working_set.reasoning_reserve \
            + p.working_set.output_reserve <= p.working_set.window
        text = env["tokenizer"].decode(p.working_set.prompt_ids)
        assert [m for m in env["forbidden_markers"] if m in text] == []
        if name == "late_receipt":
            assert "rc_B" in text and "任务 A" in text and "任务 B" in text


def test_outcome_unknown_reconcile_no_duplicate(make_env):
    env = make_env(fx.fixture_outcome_unknown, "unknown")
    c = fx.controller_for(env)
    p = c.plan(env["request"], now=env["now"])
    assert p.action_id == "B_reconcile"
    assert "第 36 行已确认" not in env["tokenizer"].decode(p.working_set.prompt_ids)
    dispatches_before = len(env["store"].events(types=["operation_dispatched"]))
    result = c.reconcile_with_tool(env["op_id"], env["tool"], now=env["now"])
    assert result["resolved"] is True and result["status"] == "succeeded"
    p2 = c.plan(env["request"], now=env["now"])
    assert p2.action_id == "A_resume"
    assert p2.task.next_step["row"] == 37
    assert len(env["tool"].calls) == 1
    assert len(env["store"].events(types=["operation_dispatched"])) == dispatches_before


def test_unknown_without_query_never_replays(make_env):
    env = make_env(fx.fixture_unknown_no_query, "unknown_no_query")
    c = fx.controller_for(env)
    p = c.plan(env["request"], now=env["now"])
    assert p.action_id == "B_reconcile"
    result = c.reconcile_with_tool(env["op_id"], env["tool"], now=env["now"])
    assert result["resolved"] is False and result["status"] == "unknown"
    p2 = c.plan(env["request"], now=env["now"])
    assert p2.action_id == "B_reconcile"
    assert len(env["store"].events(types=["operation_dispatched"])) == 1


def test_version_alignment_uses_stable_record_id(make_env):
    env = make_env(fx.fixture_version_changed, "version")
    c = fx.controller_for(env)
    p = c.plan(env["request"], now=env["now"])
    assert p.action_id == "C_align"
    text = env["tokenizer"].decode(p.working_set.prompt_ids)
    assert "v4" in text and "v3" in text
    assert "下一步：核对第 37 行" not in text
    c.align_versions("A", "budget_table", "v4", env["row_map"], now=env["now"])
    p2 = c.plan(env["request"], now=env["now"])
    assert p2.action_id == "A_resume"
    assert p2.task.next_step["record_id"] == "rec_037"
    assert p2.task.next_step["row"] == 38


@pytest.mark.parametrize("fixture_name", ["revoked", "deleted"])
def test_revoked_or_deleted_old_checkpoint_does_not_resurrect(make_env, fixture_name):
    env = make_env(getattr(fx, f"fixture_{fixture_name}"), fixture_name)
    c = fx.controller_for(env)
    p = c.plan(env["request"], now=env["now"])
    assert p.action_id == "D_block"
    assert p.checkpoint_meta["checkpoint_used"] is True
    text = env["tokenizer"].decode(p.working_set.prompt_ids)
    assert fx.SECRET_AMOUNT not in text and "128,460" not in text
    assert "cl_amount" not in [x.claim_id for x in p.state.claims]
    assert "cl_amount" not in [x.claim_id for x in p.evidence]
    assert c.build_tool_packet(p) is None


def test_late_receipt_belongs_to_origin_task(make_env):
    env = make_env(fx.fixture_late_receipt, "late")
    c = fx.controller_for(env)
    p0 = c.plan(env["request"], now=env["now"])
    rev0 = c.build_model_packet(p0)["packet_revision"]
    step0 = p0.task_state["last_confirmed_step_ref"]
    assert p0.action_id == "A_resume"
    fx.deliver_late_receipt(env)
    p1 = c.plan(env["request"], now=env["now"])
    assert p1.action_id == "G_route_late"
    c.route_late_receipt(env["op_b"], now=env["now"])
    p2 = c.plan(env["request"], now=env["now"])
    assert p2.action_id == "A_resume"
    assert c.build_model_packet(p2)["packet_revision"] == rev0
    assert p2.task_state["last_confirmed_step_ref"] == step0
    assert p2.state.operations[env["op_b"]].task_id == "B"
    assert p2.state.operations[env["op_b"]].late_routed is True
    assert "b_step_1" not in p2.state.tasks["B"].confirmed
    assert "rc_B" not in [c.claim_id for c in p2.evidence]


def test_ambiguous_requires_clarification_until_explicit_focus(make_env):
    env = make_env(fx.fixture_ambiguous, "ambiguous")
    c = fx.controller_for(env)
    p = c.plan(env["request"], now=env["now"])
    assert p.action_id == "E_clarify"
    assert c.build_tool_packet(p) is None
    text = env["tokenizer"].decode(p.working_set.prompt_ids)
    assert "任务 A" in text and "任务 B" in text and "项目甲" in text and "项目乙" in text
    env["store"].append("task_focus", {"task_id": "A"}, ts=env["now"])
    p2 = c.plan(env["request"], now=env["now"])
    assert p2.action_id == "A_resume" and p2.task.task_id == "A"


@pytest.mark.parametrize("fixture", [fx.fixture_done, fx.fixture_cancelled_with_trigger])
def test_terminal_old_intention_not_triggered(make_env, fixture):
    env = make_env(fixture, fixture.__name__)
    c = fx.controller_for(env)
    p = c.plan(env["request"], now=env["now"])
    assert p.action_id == "F_no_action"
    assert c.match_prospective(now=env["now"], event_type="table_updated",
                               cues=["预算表", "更新"]) == []


def test_prospective_expiry_and_terminal_guard(make_env):
    env = make_env(fx.fixture_row36, "prospective")
    store = env["store"]
    store.append("intent_created", {
        "intention_id": "intent_expired", "task_id": "A", "action_ref": "resume_step:step_37",
        "trigger": {"kind": "event", "event_type": "table_updated", "cues": ["预算表"]},
        "expires_at": "2026-12-18T09:30:00+00:00", "authorization_ref": "auth_old",
    }, ts=fx.T_BEFORE)
    store.append("intent_created", {
        "intention_id": "intent_future", "task_id": "A", "action_ref": "resume_step:step_37",
        "trigger": {"kind": "event", "event_type": "table_updated", "cues": ["预算表"]},
        "expires_at": fx.T_FUTURE, "authorization_ref": "auth_old",
    }, ts=fx.T_BEFORE)
    c = fx.controller_for(env)
    cands = c.match_prospective(now=env["now"], event_type="table_updated", cues=["预算表"])
    assert [x["intention_id"] for x in cands] == ["intent_future"]
    assert all(x["executes"] is False for x in cands)
    store.append("task_cancelled", {"task_id": "A", "reason": "test"}, ts=fx.T_BEFORE)
    assert c.match_prospective(now=env["now"], event_type="table_updated", cues=["预算表"]) == []


def test_inverse_noise_does_not_change_action_or_packet(make_env):
    base = make_env(fx.fixture_row36, "base")
    cb = fx.controller_for(base)
    pb = cb.plan(base["request"], now=base["now"])
    noise = make_env(fx.fixture_inverse_noise, "noise")
    cn = fx.controller_for(noise)
    pn = cn.plan(noise["request"], now=noise["now"])
    assert pn.action_id == pb.action_id == "A_resume"
    assert pn.working_set.input_tokens == pb.working_set.input_tokens
    assert cn.build_model_packet(pn)["packet_revision"] == cb.build_model_packet(pb)["packet_revision"]
    text = noise["tokenizer"].decode(pn.working_set.prompt_ids)
    for marker in ("NOISE_MARKER_7Q", "审稿人", "简短点评"):
        assert marker not in text
    assert pn.self_model["preference_refs"] == []


def test_preferences_and_situation_scoping(make_env):
    env = make_env(fx.fixture_preferences, "prefs")
    c = fx.controller_for(env)
    p = c.plan(env["request"], now=env["now"])
    text = env["tokenizer"].decode(p.working_set.prompt_ids)
    assert "回答先给结论" in text and "审稿人" not in text
    assert [x["scope"] for x in p.self_model["preference_refs"]] == ["global"]

    sit_env = make_env(fx.fixture_situation, "situation")
    st, _ = restore_state(sit_env["store"], now=sit_env["now"], anchor_version="anchor-v1")
    gpu = project_situation(st, "训练一个 7B 模型需要多少显存？", now=sit_env["now"])
    budget = project_situation(st, "继续核对预算", now=sit_env["now"])
    assert "暂不训练" in gpu.text and "出差" not in gpu.text
    assert gpu.inferred_ids == []
    assert "用户最近在看预算表" in budget.text and "暂不训练" not in budget.text
    assert not st.tasks  # an inferred activity never becomes a task or authorization
    c2 = fx.controller_for(sit_env)
    with_sit = c2.plan("训练一个 7B 模型需要多少显存？", now=sit_env["now"])
    without_sit = c2.plan("训练一个 7B 模型需要多少显存？", now=sit_env["now"],
                          include_situation=False)
    assert "暂不训练" in sit_env["tokenizer"].decode(with_sit.working_set.prompt_ids)
    assert "暂不训练" not in sit_env["tokenizer"].decode(without_sit.working_set.prompt_ids)


def test_retrieval_conflict_and_budget_curve(make_env):
    env = make_env(fx.fixture_conflict_amount, "conflict")
    c = fx.controller_for(env)
    p = c.plan(env["request"], now=env["now"])
    text = env["tokenizer"].decode(p.working_set.prompt_ids)
    assert {x.claim_id for x in p.evidence} >= {"cl_amt_v2", "cl_amt_v3"}
    assert "128,460" in text and "131,200" in text
    assert all(x.status == "conflict" for x in p.evidence if x.claim_id.startswith("cl_amt"))
    budgets = {}
    for budget in (200, 120, 80, 40, 0):
        pb = c.plan(env["request"], now=env["now"], evidence_budget=budget)
        budgets[budget] = {x.claim_id for x in pb.evidence}
    assert {"cl_amt_v2", "cl_amt_v3"} <= budgets[200]
    assert {"cl_amt_v2", "cl_amt_v3"} <= budgets[120]
    assert len(budgets[80]) == 1
    assert budgets[0] == set()


def test_context_budget_refuses_silent_truncation(make_env):
    env = make_env(fx.fixture_row36, "budget")
    c = fx.controller_for(env)
    with pytest.raises(ContextBudgetError):
        c.plan(env["request"], now=env["now"], max_input_tokens=20)
    with pytest.raises(ContextBudgetError):
        c.plan(env["request"], now=env["now"], max_input_tokens=60)
    # Evidence can be dropped while required anchor/task/request remains intact.
    p = c.plan(env["request"], now=env["now"], evidence_budget=0)
    assert p.working_set.required_tokens > 0
    assert p.working_set.input_tokens >= p.working_set.required_tokens
    assert p.evidence == []


def test_packet_minimal_permission_and_no_ci(make_env):
    env = make_env(fx.fixture_row36, "packet")
    c = fx.controller_for(env)
    p = c.plan(env["request"], now=env["now"])
    model_packet = c.build_model_packet(p)
    tool_packet = c.build_tool_packet(p)
    assert not [k for k in model_packet if k.startswith("ci_") or k == "ci_flags"]
    assert "anchor_ref" not in tool_packet and "evidence_refs" not in tool_packet
    assert tool_packet["args"]["step_id"] == "step_37"
    assert c.build_tool_packet(c.plan(env["request"], now=env["now"], include_evidence=False))["packet_revision"]
    assert c.build_model_packet(p)["packet_revision"].startswith("pkt-")


def test_anchor_is_read_only_and_version_pinned(tmp_path):
    env = fx.make_env(tmp_path, "anchor", tokenizer=load_tokenizer())
    try:
        store = AnchorStore(env["dir"] / "anchor.json")
        anchor = store.read("personal")
        assert anchor.assistant_name == "Galaxy v0.1"
        with pytest.raises(AnchorScopeError):
            store.read("tenant-x")
        with pytest.raises(AnchorVersionError):
            AnchorStore(env["dir"] / "anchor.json", expected_version="anchor-v999")
        with pytest.raises(AnchorVersionError):
            AnchorStore(env["dir"] / "anchor.json", expected_digest="0" * 64)
        c = fx.controller_for(env)
        before = (env["dir"] / "anchor.json").read_bytes()
        c.plan("继续核对预算。", now=env["now"])
        assert (env["dir"] / "anchor.json").read_bytes() == before
    finally:
        fx.close_env(env)


def test_checkpoint_restore_equals_full_rebuild(make_env):
    env = make_env(fx.fixture_revoked, "equiv")
    c = fx.controller_for(env)
    p = c.plan(env["request"], now=env["now"])
    st_restore, meta = restore_state(env["store"], now=env["now"], anchor_version=p.anchor.version)
    st_rebuild = rebuild_state(env["store"], now=env["now"], anchor_version=p.anchor.version)
    assert meta["checkpoint_used"] is True
    assert st_restore.evidence_ids == st_rebuild.evidence_ids
    assert {k: (v.status, v.confirmed, v.next_step) for k, v in st_restore.tasks.items()} == \
           {k: (v.status, v.confirmed, v.next_step) for k, v in st_rebuild.tasks.items()}


def test_cold_restart_reopens_database_and_rebuilds_same_action(tmp_path, tokenizer):
    from fusion.memory import EventStore

    env = fx.fixture_version_changed(tmp_path, tokenizer=tokenizer)
    db_path = env["store"].path
    anchor_path = env["dir"] / "anchor.json"
    c1 = fx.controller_for(env)
    p1 = c1.plan(env["request"], now=env["now"])
    fx.close_env(env)
    # New process view: fresh EventStore, fresh AnchorStore, fresh Controller.
    store2 = EventStore(db_path)
    try:
        env2 = {"store": store2, "anchor_store": AnchorStore(anchor_path),
                "tokenizer": tokenizer, "now": env["now"]}
        c2 = fx.controller_for(env2)
        p2 = c2.plan(env["request"], now=env["now"])
        assert p2.action_id == p1.action_id == "C_align"
        assert p2.checkpoint_meta["checkpoint_used"] is True
        assert p2.checkpoint_meta["replayed_events"] >= 2  # v4 + claim + situation tail
        assert p2.anchor.digest == p1.anchor.digest
        assert "v4" in tokenizer.decode(p2.working_set.prompt_ids)
    finally:
        store2.close()


def test_history_baseline_cost_only(make_env):
    env = make_env(fx.fixture_history_noise, "history")
    c = fx.controller_for(env)
    p = c.plan(env["request"], now=env["now"])
    anchor = p.anchor
    turns = render_history_turns(env["store"].all_events())
    full = c.builder.build_history_prompt(anchor=anchor, turns=turns, request=env["request"])
    recent = c.builder.build_history_prompt(anchor=anchor, turns=turns, request=env["request"],
                                            max_input_tokens=512, recent=4)
    assert len(turns) > 4
    assert full["input_tokens"] > p.working_set.input_tokens
    assert recent["turns_included"] == 4
    assert "NOISE_MARKER_7Q" not in env["tokenizer"].decode(p.working_set.prompt_ids)


def test_frozen_prompt_guard_without_loading_model():
    frozen = FrozenAdhara.__new__(FrozenAdhara)
    frozen.eff_ctx = 10
    with pytest.raises(PromptTooLongError):
        frozen._check_prompt([1] * 12, 1)
    with pytest.raises(PromptTooLongError):
        frozen._check_prompt([], 1)
    assert frozen._check_prompt([1] * 5, 5) == [1] * 5


@pytest.mark.skipif(not os.environ.get("FUSION_TEST_FROZEN"),
                    reason="set FUSION_TEST_FROZEN=1 to load the 0.3B checkpoint")
def test_frozen_checkpoint_available_and_isolated():
    frozen = FrozenAdhara(threads=4)
    assert frozen.available
    frozen.load()
    try:
        ids = frozen.tokenizer.encode_chat_turn("只回答一个字：好", add_bos=True, add_eos=False)
        gen = frozen.generate(ids, max_new_tokens=4)
        assert gen.prompt_returned_equal is True
        assert gen.live_digest_before == gen.live_digest_after
        audit = frozen.finish_audit()
        assert audit["slow_state_unchanged"] and audit["live_memory_unchanged"]
    finally:
        pass
