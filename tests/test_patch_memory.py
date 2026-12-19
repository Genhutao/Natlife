"""Tests for the general patchy memory interface (gist/detail patches)."""

from __future__ import annotations

import json

import pytest

from fusion.patch_memory import PatchMemory, PatchStore
from fusion.working_set import load_tokenizer


@pytest.fixture(scope="session")
def tokenizer():
    return load_tokenizer()


def make_mem(tmp_path, tokenizer, name="patches.db"):
    store = PatchStore(tmp_path / name)
    return PatchMemory(store, tokenizer=tokenizer)


def test_gist_first_and_detail_on_demand(tmp_path, tokenizer):
    mem = make_mem(tmp_path, tokenizer)
    env = mem.remember_episode(
        scope="personal",
        gist="昨天核对了预算表，确认到第 36 行，并标记了异常",
        details=[
            {"gist": "预算表金额", "content": "金额为 128,460 元", "cues": ["预算表", "金额"]},
            {"gist": "预算表回执", "content": "回执 rc_36，第 36 行已确认", "cues": ["预算表", "回执"]},
        ],
        cues=["预算表", "核对", "第36行"],
        source_refs=["budget_table", "user_message:1"],
        theme="预算表",
    )
    # Scan through details only when the episode is activated.
    view = mem.activate(["预算表"], scope="personal", goal="昨天做了什么", budget_tokens=300)
    ids = [p.patch_id for p in view.patches]
    assert env["episode_id"] in ids
    assert not any(mem.store.get(d).type == "detail" for d in ids)
    assert view.detail_refs[env["episode_id"]]
    assert view.token_count > 0

    # Detail is not needed for a gist recall.
    gist_only = mem.reconstruct("昨天预算表做了什么？", scope="personal", include_details=False)
    assert "昨天核对了预算表" in gist_only["text"]
    assert "128,460" not in gist_only["text"]
    assert gist_only["detail_refs"]
    assert {x["label"] for x in gist_only["items"]} >= {"gist"}

    # Asking for details expands the linked detail patches.
    detailed = mem.reconstruct("预算表金额和回执是什么？", scope="personal", include_details=True)
    assert "128,460" in detailed["text"]
    assert "rc_36" in detailed["text"]
    assert any(x["type"] == "detail" and x["label"] == "retrieved_detail" for x in detailed["items"])

    # Direct expand returns children within budget.
    exp = mem.expand(env["episode_id"], scope="personal", budget_tokens=500)
    assert {p.patch_id for p in exp["patches"]} == set(env["detail_ids"])


def test_scope_isolation_and_persistence(tmp_path, tokenizer):
    mem = make_mem(tmp_path, tokenizer, "one.db")
    mem.remember_episode(scope="alice", gist="Alice 的预算表核对到第 36 行", cues=["预算表"])
    mem.remember_episode(scope="bob", gist="Bob 的预算表核对到第 12 行", cues=["预算表"])
    view = mem.activate(["预算表"], scope="alice", budget_tokens=200)
    assert [p.scope for p in view.patches] == ["alice"]
    assert "Alice" in view.patches[0].gist
    mem.store.close()

    # Reopen from disk: patches and links survive; no working-memory state is needed.
    store2 = PatchStore(tmp_path / "one.db")
    try:
        mem2 = PatchMemory(store2, tokenizer=tokenizer)
        view2 = mem2.activate(["预算表"], scope="bob", budget_tokens=200)
        assert view2.patches and "Bob" in view2.patches[0].gist
        assert mem2.reconstruct("预算表", scope="alice", include_details=False)["text"]
    finally:
        store2.close()


def test_claim_conflicts_are_not_silently_merged(tmp_path, tokenizer):
    mem = make_mem(tmp_path, tokenizer)
    mem.add_claim(scope="personal", subject="预算表", predicate="金额", value="128,460 元",
                  source_refs=["budget_table/v2"], cues=["预算表", "金额"])
    mem.add_claim(scope="personal", subject="预算表", predicate="金额", value="131,200 元",
                  source_refs=["budget_table/v3"], cues=["预算表", "金额"])
    conf = mem.detect_conflicts(scope="personal")
    assert len(conf) == 1
    assert set(conf[0]["values"]) == {"128,460 元", "131,200 元"}

    rec = mem.reconstruct("预算表金额现在是多少？", scope="personal", include_details=False)
    values = [x["text"] for x in rec["items"] if x["type"] == "claim"]
    assert "128,460 元" in values and "131,200 元" in values
    assert rec["conflicts"]
    assert "unresolved_conflict" in rec["gaps"]


def test_consolidation_links_concept_to_episodes_and_is_idempotent(tmp_path, tokenizer):
    mem = make_mem(tmp_path, tokenizer)
    e1 = mem.remember_episode(scope="personal", gist="周一核对预算表到第 36 行", cues=["预算表"],
                              details=[{"content": "回执 rc_1"}], theme="预算表",
                              source_refs=["budget_table"])
    e2 = mem.remember_episode(scope="personal", gist="周二又核对预算表到第 37 行", cues=["预算表"],
                              details=[{"content": "回执 rc_2"}], theme="预算表",
                              source_refs=["budget_table"])
    out1 = mem.consolidate(scope="personal", summary="预算表核对已推进到第 37 行")
    assert len(out1) == 1 and out1[0]["created"] is True
    concept = mem.store.get(out1[0]["concept_id"])
    assert concept is not None and concept.type == "concept"
    assert "第 37 行" in concept.gist
    assert set(out1[0]["episodes"]) == {e1["episode_id"], e2["episode_id"]}
    links = mem.store.links_from(concept.patch_id)
    assert {(l.dst, l.relation) for l in links} >= {
        (e1["episode_id"], "derived_from"), (e2["episode_id"], "derived_from")}
    # Running again updates the same concept rather than duplicating it.
    out2 = mem.consolidate(scope="personal", summary="预算表核对已推进到第 37 行")
    assert out2[0]["created"] is False and out2[0]["concept_id"] == concept.patch_id
    concepts = [p for p in mem.store.list(scope="personal") if p.type == "concept"]
    assert len(concepts) == 1

    # Expand from concept to episodes and their details.
    exp = mem.expand(concept.patch_id, scope="personal", budget_tokens=800)
    types = {p.type for p in exp["patches"]}
    assert "episode" in types and "detail" in types
    rec = mem.reconstruct("预算表总体进展", scope="personal", include_details=False)
    assert any("第 37 行" in x["text"] for x in rec["items"])


def test_forget_and_delete_source_no_resurrection(tmp_path, tokenizer):
    mem = make_mem(tmp_path, tokenizer)
    e = mem.remember_episode(scope="personal", gist="预算表核对到第 36 行", cues=["预算表"],
                             details=[{"content": "金额 128,460 元"}], theme="预算表",
                             source_refs=["budget_table"])
    mem.consolidate(scope="personal", summary="预算表已核对", min_episodes=1)
    concept_ids = [p.patch_id for p in mem.store.list(scope="personal") if p.type == "concept"]
    assert concept_ids

    deleted = mem.delete_source("budget_table", scope="personal", reason="user_deleted")
    assert e["episode_id"] in deleted and e["detail_ids"][0] in deleted
    assert set(concept_ids).issubset(set(deleted))
    # Nothing from the deleted source can be activated, reconstructed or exported.
    view = mem.activate(["预算表"], scope="personal")
    assert view.patches == []
    rec = mem.reconstruct("预算表金额", scope="personal", include_details=True)
    assert rec["items"] == [] and rec["gaps"] == ["no_matching_memory"]
    assert "128,460" not in rec["text"]
    assert mem.export_training_examples(scope="personal") == []


def test_self_test_rehearsal_and_export_do_not_change_weights(tmp_path, tokenizer):
    mem = make_mem(tmp_path, tokenizer)
    mem.add_claim(scope="personal", subject="预算表", predicate="版本", value="v4",
                  source_refs=["budget_table"], cues=["预算表", "版本"])
    mem.remember_episode(scope="personal", gist="昨天核对了预算表到第 36 行", cues=["预算表"],
                         source_refs=["user_message:1"], theme="预算表")
    items = mem.self_test(scope="personal", max_items=5)
    assert len(items) == 2
    claim_item = next(x for x in items if x["type"] == "claim")
    assert "预算表" in claim_item["prompt"]
    assert "v4" == claim_item["expected"]

    ok = mem.record_recall(claim_item["patch_id"], "v4", now="2026-12-19T10:00:00+00:00")
    assert ok["passed"] is True and ok["weights_changed"] is False
    bad = mem.record_recall(claim_item["patch_id"], "不知道", now="2026-12-19T10:00:00+00:00")
    assert bad["passed"] is False
    assert mem.store.attempts(claim_item["patch_id"])

    examples = mem.export_training_examples(scope="personal")
    assert examples and all(x["weight_update"] is False for x in examples)
    assert any("v4" == x["response"] for x in examples)
    # Export excludes un-sourced facts when required.
    mem.add_claim(scope="personal", subject="猜测", predicate="金额", value="999 元")
    examples2 = mem.export_training_examples(scope="personal", require_sources=True)
    assert all(x["source_refs"] for x in examples2)


def test_activation_budget_is_bounded(tmp_path, tokenizer):
    mem = make_mem(tmp_path, tokenizer)
    for i in range(5):
        mem.remember_episode(scope="personal", gist=f"项目记录 {i}：" + "内容" * 20 + "预算表",
                             cues=["预算表"], details=[f"细节 {i}"])
    view = mem.activate(["预算表"], scope="personal", budget_tokens=40, max_patches=10)
    assert view.token_count <= 40
    assert len(view.patches) < 5
    assert view.excluded_ids
    # Detail-only activation respects a smaller half-budget.
    dview = mem.activate(["项目记录"], scope="personal", include_details=True,
                         budget_tokens=40, max_patches=10)
    assert dview.token_count <= 40
