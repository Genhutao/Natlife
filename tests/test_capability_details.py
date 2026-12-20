"""Focused regression for capability-detail fixes found in the internal audit.

Covers:
- feedback list now joins the feedback event payload (rating/text/adjustments/
  relationship/warnings) instead of returning only the bare feedback row;
- strict_roleplay_isolation=false actually lets roleplay memories participate in
  normal retrieval (default true keeps them isolated);
- outbox dead-letter: 5 failed deliveries -> status "dead", then already_final;
- auto_consolidate is an explicit reserved flag (default false; consolidation is
  manual via /api/memory/consolidate), KB is disabled by default (reserved);
- role assignment / identity-question guard / explicit role exit via chat;
- look action marks unnoted observations noticed (also covered in phone tests).
"""

from __future__ import annotations

import pytest

from galaxy_test_servers import ServerFactory


@pytest.fixture(scope="module")
def factory():
    f = ServerFactory()
    try:
        yield f
    finally:
        f.close()


def test_feedback_list_carries_rating_text_adjustments_and_relationship(factory):
    srv = factory(name="cap_feedback")
    c = srv.client
    tid = c.post("/api/threads", json={"title": "反馈详情"})["thread"]["id"]
    fb = c.post("/api/feedback", json={
        "thread_id": tid,
        "query": "这轮回复怎么样？",
        "output": "回复正文",
        "target": "reply",
        "rating": 5,
        "text": "语气很贴合，但动作描述可以更短",
        "verified": True,
        "adjustments": [
            {"group": "temperament", "field": "mood", "value": 0.2, "reason": "用户反馈语气贴合"},
        ],
        "relationship": {"person": "user", "closeness": 0.55, "trust": 0.6},
    })
    assert fb["ok"] is True
    assert fb["relationship"]["updated"], fb["relationship"]
    items = c.get("/api/feedback", params={"limit": 10})["items"]
    row = next(x for x in items if x["id"] == fb["feedback_id"])
    assert row["rating"] == 5
    assert row["text"] == "语气很贴合，但动作描述可以更短"
    assert row["target"] == "reply"
    assert row["verified"] is True
    assert isinstance(row["adjustments"], list) and len(row["adjustments"]) == 1
    assert row["adjustments"][0]["group"] == "temperament"
    assert row["relationship"]["person"] == "user"
    assert len(row["relationship"]["updated"]) >= 1
    assert isinstance(row["warnings"], list)
    # Event payload carries the same full feedback detail.
    ev = c.get(f"/api/events/{fb['event_id']}")["event"]
    assert ev["topic"] == "feedback"
    assert ev["payload"]["rating"] == 5
    assert ev["payload"]["text"] == "语气很贴合，但动作描述可以更短"
    assert ev["payload"]["relationship"]["person"] == "user"
    assert len(ev["payload"]["adjustments"]) >= 1


def test_strict_roleplay_isolation_flag_controls_memory_visibility(factory):
    # Default (true): roleplay memory is isolated from normal context/search.
    s1 = factory(name="cap_iso_on")
    c1 = s1.client
    t1 = c1.post("/api/threads", json={"title": "隔离-开"})["thread"]["id"]
    c1.post("/api/memory", json={
        "kind": "episode", "gist": "角色剧情：骑士的剑叫星辉", "cues": ["星辉", "骑士"],
        "roleplay": True, "thread_id": t1,
    })
    ctx1 = c1.post("/api/context", json={"text": "星辉 骑士", "thread_id": t1})
    assert "角色剧情：骑士的剑叫星辉" not in ctx1["system"]
    assert ctx1["memory_search"]["items"] == []
    ctx1_allow = c1.post("/api/context", json={"text": "星辉 骑士", "thread_id": t1, "allow_roleplay": True})
    assert "角色剧情：骑士的剑叫星辉" in ctx1_allow["system"]

    # Opt-out (strict_roleplay_isolation=false): roleplay memory participates in normal retrieval.
    s2 = factory(name="cap_iso_off", env={"GALAXY_PLUGIN_STRICT_ROLEPLAY_ISOLATION": "0"})
    c2 = s2.client
    assert c2.get("/api/config")["strict_roleplay_isolation"] is False
    t2 = c2.post("/api/threads", json={"title": "隔离-关"})["thread"]["id"]
    c2.post("/api/memory", json={
        "kind": "episode", "gist": "角色剧情：骑士的剑叫星辉", "cues": ["星辉", "骑士"],
        "roleplay": True, "thread_id": t2,
    })
    ctx2 = c2.post("/api/context", json={"text": "星辉 骑士", "thread_id": t2})
    assert "角色剧情：骑士的剑叫星辉" in ctx2["system"], "opt-out should allow roleplay memory in normal context"
    assert any(m["gist"].startswith("角色剧情") for m in ctx2["memory_search"]["items"])


def test_outbox_dead_letter_after_five_failures(factory):
    srv = factory(name="cap_dead")
    c = srv.client
    item = c.post("/api/outbox", json={"channel": "qq", "to": "u1", "content": "死信测试"})["item"]
    oid = item["id"]
    for i in range(1, 5):
        r = c.post(f"/api/outbox/{oid}/deliver", json={"success": False, "error": f"timeout #{i}"})
        assert r["ok"] is False
        assert r["item"]["status"] == "failed"
        assert r["item"]["retry_count"] == i
    fifth = c.post(f"/api/outbox/{oid}/deliver", json={"success": False, "error": "timeout #5"})
    assert fifth["ok"] is False
    assert fifth["item"]["status"] == "dead"
    assert fifth["item"]["retry_count"] == 5
    assert fifth["item"]["error"] == "timeout #5"
    # dead is final: further deliveries report already_final and do not change status/retry.
    again = c.post(f"/api/outbox/{oid}/deliver", json={"success": True, "receipt": {"late": True}})
    assert again["already_final"] is True
    assert again["item"]["status"] == "dead" and again["item"]["retry_count"] == 5
    stats = c.get("/api/outbox")["by_status"]
    assert stats["dead"] == 1 and stats["failed"] == 0
    # A failed delivery still emits outbox_delivered + failed ledger action.
    evs = c.get("/api/events", params={"topic": "outbox_delivered", "limit": 100})["events"]
    assert len(evs) == 5
    assert any(e["payload"]["status"] == "dead" for e in evs), "fifth failed delivery should emit status=dead"
    assert any(e["payload"]["status"] == "failed" for e in evs)


def test_reserved_flags_defaults_and_env_overrides(factory):
    srv = factory(name="cap_flags")
    c = srv.client
    cfg = c.get("/api/config")
    assert cfg["kb"]["enabled"] is False and cfg["kb"]["url"] == "http://127.0.0.1:8765"
    assert cfg["auto_consolidate"] is False, "reserved auto_consolidate must not pretend to be active"
    assert cfg["strict_roleplay_isolation"] is True

    srv2 = factory(name="cap_flags_env", env={
        "GALAXY_PLUGIN_AUTO_CONSOLIDATE": "1",
        "GALAXY_KB_ENABLED": "1",
        "GALAXY_KB_URL": "http://127.0.0.1:9",
    })
    cfg2 = srv2.client.get("/api/config")
    assert cfg2["auto_consolidate"] is True
    assert cfg2["kb"]["enabled"] is True and cfg2["kb"]["url"] == "http://127.0.0.1:9"
    # kb is a reserved hook: enabled but unreachable must not break chat/context.
    r = srv2.client.post("/api/chat", json={"text": "你好"})
    assert r["ok"] is True and r["speech"]


def test_role_assignment_identity_question_and_explicit_exit_via_chat(factory):
    srv = factory(name="cap_role", script=[
        {"speech": "我叫 Galaxy v0.1。", "actions": []},
        {"speech": "我是一名骑士，愿为你守桥。", "actions": []},
        {"speech": "好，正常说话。", "actions": []},
        {"speech": "好，正常说话。", "actions": []},
    ])
    c = srv.client
    tid = c.post("/api/threads", json={"title": "角色门控"})["thread"]["id"]

    # Identity question must not auto-enter roleplay.
    ident = c.post("/api/chat", json={"text": "你叫什么名字？", "thread_id": tid})
    assert ident["roleplay"] is False and ident["role"] is None

    # Role assignment enters roleplay (auto-detected).
    rp = c.post("/api/chat", json={"text": "我们来角色扮演，你是骑士，我是公主。", "thread_id": tid})
    assert rp["roleplay"] is True
    assert "骑士" in rp["speech"]

    # Explicit exit phrase ends auto-roleplay (no role mask to clear).
    ex = c.post("/api/chat", json={"text": "好了，不用扮演了，恢复正常说话。", "thread_id": tid})
    assert ex["roleplay"] is False and ex["role"] is None
    assert c.get(f"/api/threads/{tid}")["thread"]["active_role"] is None

    # With an active short-term role mask, the exit phrase clears it and records
    # role_cleared(reason=role_exit).
    c.post(f"/api/threads/{tid}/role", json={"name": "骑士", "detail": "守桥人"})
    assert c.get(f"/api/threads/{tid}")["thread"]["active_role"]["name"] == "骑士"
    ex2 = c.post("/api/chat", json={"text": "好了，不用扮演了，恢复正常说话。", "thread_id": tid})
    assert ex2["roleplay"] is False and ex2["role"] is None
    detail = c.get(f"/api/threads/{tid}")
    assert detail["thread"]["active_role"] is None
    assert any(e["topic"] == "role_cleared" and e["payload"].get("reason") == "role_exit"
               for e in detail["events"])


def test_look_action_marks_unnoted_observations(factory):
    srv = factory(name="cap_look")
    c = srv.client
    tid = c.post("/api/threads", json={"title": "观察门控"})["thread"]["id"]
    c.post("/api/ext/world", json={"source": "sensor", "kind": "observation", "text": "门铃响了",
                                   "thread_id": tid, "noticed": False})
    ctx = c.post("/api/context", json={"text": "有动静吗", "thread_id": tid})
    assert "门铃响了" not in ctx["system"]
    look = c.post("/api/world/act", json={"intent": "look", "target": "room", "thread_id": tid})
    assert look["ok"] is True
    assert look["effects"]["looked"] is True and look["effects"]["noticed_observations"] >= 1
    assert look["observation"]
    ctx2 = c.post("/api/context", json={"text": "有动静吗", "thread_id": tid})
    assert "门铃响了" in ctx2["system"]
