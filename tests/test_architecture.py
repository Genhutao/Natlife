"""Architecture-level regression tests for internal handling details.

Covers the internal-architecture round:
- the hub mutex is released around slow model calls: while an upstream call is in
  flight, /api/state, /api/health and /api/events stay responsive, and two chats
  on different threads run concurrently instead of serializing;
- an empty JSON container ("{}"/"[]") from a model is never surfaced as speech;
- security headers and the 4 MiB payload limit keep JSON error contracts;
- (C++ selftest) nested DB transactions use savepoints: inner rollback, nested
  commit, and outer rollback semantics.
"""

from __future__ import annotations

import json
import threading
import time

import pytest
import requests

from galaxy_test_servers import MockOpenAIServer, MockResponse, ServerFactory


@pytest.fixture(scope="module")
def factory():
    f = ServerFactory()
    try:
        yield f
    finally:
        f.close()


def _openai_body(speech: str) -> dict:
    content = json.dumps({
        "speech": speech, "actions": [], "memory_writes": [], "outbox": [],
        "state_updates": [], "citations": [], "internal_notes": "",
    }, ensure_ascii=False)
    return {
        "id": "chatcmpl-arch-slow",
        "object": "chat.completion",
        "created": 1730000000,
        "model": "slow-model",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
    }


def _post(base: str, path: str, body: dict, timeout: float = 20.0) -> requests.Response:
    return requests.post(base + path, json=body, timeout=timeout)


def test_slow_upstream_does_not_block_state_health_or_parallel_chats(factory):
    delay = 1.0
    with MockOpenAIServer(name="arch-slow-upstream") as mock:
        mock.respond_with(MockResponse(json=_openai_body("慢回复"), delay=delay))
        srv = factory(name="arch_slow", env={
            "GALAXY_UPSTREAM_BASE_URL": mock.base_url,
            "GALAXY_UPSTREAM_API_KEY": "test-upstream-key",
            "GALAXY_UPSTREAM_MODEL": "slow-model",
            "GALAXY_MAIN_PROVIDER": "upstream",
        })
        c = srv.client
        base = srv.base_url
        ta = c.post("/api/threads", json={"title": "慢调用 A"})["thread"]["id"]

        result: dict = {}

        def slow_chat():
            t0 = time.time()
            r = _post(base, "/api/chat", {"text": "慢一点回复", "thread_id": ta, "provider": "upstream"})
            result["elapsed"] = time.time() - t0
            result["status"] = r.status_code
            result["json"] = r.json() if r.status_code == 200 else None

        th = threading.Thread(target=slow_chat, daemon=True)
        th.start()
        time.sleep(0.18)
        # The provider call is in flight now; read endpoints must not wait for it.
        lat = {}
        for path in ("/api/state", "/health", "/api/events?limit=1", "/api/world"):
            t0 = time.time()
            r = requests.get(base + path, timeout=5)
            lat[path] = time.time() - t0
            assert r.status_code == 200, (path, r.status_code, r.text[:200])
            assert lat[path] < 0.5, f"{path} was blocked by the slow model call: {lat[path]:.2f}s"
        th.join(timeout=10)
        assert result.get("status") == 200 and result.get("json"), result
        assert result["json"]["speech"] == "慢回复"
        assert result["json"]["provider"]["mode"] == "upstream"
        assert not result["json"]["provider"].get("fallback")
        assert result["elapsed"] >= delay * 0.8, result

        # Two slow chats on different threads should overlap: ~1x delay, not 2x.
        tb = c.post("/api/threads", json={"title": "慢调用 B"})["thread"]["id"]
        tc = c.post("/api/threads", json={"title": "慢调用 C"})["thread"]["id"]
        out: dict = {}

        def run(name, tid):
            out[name] = _post(base, "/api/chat", {"text": "并行 " + name, "thread_id": tid, "provider": "upstream"})

        t0 = time.time()
        t1 = threading.Thread(target=run, args=("b", tb), daemon=True)
        t2 = threading.Thread(target=run, args=("c", tc), daemon=True)
        t1.start()
        t2.start()
        t1.join(timeout=10)
        t2.join(timeout=10)
        total = time.time() - t0
        assert out["b"].status_code == 200 and out["b"].json()["speech"] == "慢回复"
        assert out["c"].status_code == 200 and out["c"].json()["speech"] == "慢回复"
        # Serialized under the old global mutex this would be >= 2*delay; parallel ~= delay.
        assert total < delay * 1.75, f"two slow chats serialized instead of overlapping: {total:.2f}s"
        # Both turns completed and persisted independently.
        assert out["b"].json()["thread_id"] == tb and out["c"].json()["thread_id"] == tc
        assert len([e for e in c.get("/api/events", params={"thread_id": tb, "limit": 100})["events"]
                    if e["topic"] == "assistant_message"]) == 1
        assert len([e for e in c.get("/api/events", params={"thread_id": tc, "limit": 100})["events"]
                    if e["topic"] == "assistant_message"]) == 1


def test_empty_json_container_is_not_shown_as_speech(factory):
    srv = factory(name="arch_empty_json", script=["{}"])
    c = srv.client
    r = c.post("/api/chat", json={"text": "空对象测试", "provider": "mock"})
    assert r["ok"] is True
    assert r["speech"] == "" and r["reply"] == ""
    assert "invalid_json_fallback" in r["warnings"]
    assert "empty_json_fallback" in r["warnings"]
    assert "empty_speech" in r["warnings"]
    assert r["actions"] == [] and r["action_results"] == []
    evs = c.get("/api/events", params={"thread_id": r["thread_id"], "limit": 100})["events"]
    assistant = next(e for e in evs if e["topic"] == "assistant_message")
    assert assistant["payload"].get("fallback") is True
    assert assistant["payload"].get("fallback_kind") == "invalid_json"
    assert assistant["payload"].get("speech") in ("", None)
    # Also "[]" (empty JSON array) must not be shown as speech.
    srv2 = factory(name="arch_empty_arr", script=["[]"])
    r2 = srv2.client.post("/api/chat", json={"text": "空数组测试", "provider": "mock"})
    assert r2["speech"] == ""
    assert "empty_json_fallback" in r2["warnings"]


def test_prompt_truncation_reports_which_sections_were_shortened(factory):
    srv = factory(name="arch_trunc", env={"GALAXY_PLUGIN_PROMPT_MAX_CHARS": "900"})
    c = srv.client
    tid = c.post("/api/threads", json={"title": "截断元数据"})["thread"]["id"]
    c.post("/api/memory", json={"gist": "星桥项目预算" + "细节说明" * 70,
                                "cues": ["星桥项目", "预算"], "thread_id": tid})
    ctx = c.post("/api/context", json={
        "text": "预算怎么样", "thread_id": tid,
        "extra_system": "长期约束：" + "必须核验来源。" * 80,
    })
    assert ctx["truncated"] is True
    assert isinstance(ctx["truncated_sections"], list) and ctx["truncated_sections"]
    known = {s["name"] for s in ctx["sections"]} | {"history", "current_user"}
    assert set(ctx["truncated_sections"]) <= known
    total = len(ctx["system"]) + sum(len(m["content"]) for m in ctx["messages"])
    assert total <= 900
    # chat prompt + prompt version + prompt_compiled event carry the same metadata
    chat = c.post("/api/chat", json={"text": "预算怎么样" + "补充说明" * 20, "thread_id": tid, "include_prompt": True})
    prompt = chat["prompt"]
    assert prompt["truncated"] is True
    assert prompt["truncated_sections"], "chat prompt should report shortened sections"
    assert set(prompt["truncated_sections"]) <= ({s["name"] for s in prompt["sections"]} | {"history", "current_user"})
    evs = c.get("/api/events", params={"thread_id": tid, "limit": 200})["events"]
    pe = next(e for e in evs if e["topic"] == "prompt_compiled" and e["payload"].get("prompt_id") == prompt["id"])
    assert pe["payload"]["truncated"] is True
    assert pe["payload"]["truncated_sections"] == prompt["truncated_sections"]
    detail = c.get(f"/api/prompts/{prompt['id']}")["prompt"]
    assert detail["truncated"] is True
    assert detail["truncated_sections"] == prompt["truncated_sections"]


def test_world_model_predicted_branches_cover_phone_look_and_surface_put(factory):
    srv = factory(name="arch_branches")
    c = srv.client
    wm = c.get("/api/world/model")
    branches = wm["predicted_branches"]
    by_key = {}
    for b in branches:
        by_key.setdefault((b["intent"], b["target"]), []).append(b)
    # Phone actions and look are no longer cut off by the old 12-branch cap.
    for key in (("phone_look", "phone"), ("phone_reply", "phone"), ("look", "room"), ("clean", "pot")):
        assert key in by_key, f"missing predicted branch {key}; got {sorted(by_key)}"
    # preconditions reflect the phone state: not held -> phone_look/reply false; take phone true.
    assert by_key[("phone_look", "phone")][0]["preconditions_met"] is False
    assert by_key[("phone_look", "phone")][0].get("reason") == "phone not held; take phone first"
    assert by_key[("take", "phone")][0]["preconditions_met"] is True
    # put candidates exist only for held objects; take phone + book, then verify both
    # the phone-held preconditions and the two put-to-desk/pot variants.
    assert c.post("/api/world/act", json={"intent": "take", "target": "phone"})["ok"] is True
    assert c.post("/api/world/act", json={"intent": "take", "target": "book"})["ok"] is True
    wm2 = c.get("/api/world/model")
    by2 = {}
    for b in wm2["predicted_branches"]:
        by2.setdefault((b["intent"], b["target"]), []).append(b)
    b2 = {(b["intent"], b["target"]): b for b in wm2["predicted_branches"]}
    assert b2[("phone_look", "phone")]["preconditions_met"] is True
    assert b2[("phone_reply", "phone")]["preconditions_met"] is True
    puts = by2[("put", "book")]
    containers = {b.get("params", {}).get("container") for b in puts}
    assert {"pot", "desk"} <= containers, puts


def test_cors_explicit_opt_in_and_phone_ai_view_masking(factory):
    # CORS default is loopback-only; an explicit env opt-in allows a chosen origin.
    srv = factory(name="arch_cors_exact", env={"GALAXY_PLUGIN_CORS_ORIGINS": "https://app.example"})
    base = srv.base_url
    cfg = requests.get(base + "/api/config", timeout=10).json()
    assert cfg["cors_origins"] == "https://app.example"
    allowed = requests.get(base + "/api/state", headers={"Origin": "https://app.example"}, timeout=10)
    assert allowed.headers.get("Access-Control-Allow-Origin") == "https://app.example"
    assert "Origin" in (allowed.headers.get("Vary") or "")
    denied = requests.get(base + "/api/state", headers={"Origin": "https://evil.example"}, timeout=10)
    assert "Access-Control-Allow-Origin" not in denied.headers
    # Loopback origins are NOT implicitly allowed once an explicit allowlist is set.
    loop = requests.get(base + "/api/state", headers={"Origin": "http://127.0.0.1:61421"}, timeout=10)
    assert "Access-Control-Allow-Origin" not in loop.headers
    assert loop.status_code == 403 and loop.json().get("code") == "origin_forbidden"

    # Phone AI view: observer (/api/phone default) sees the inbox; view=ai masks
    # content, counts and existence until the phone is actually held.
    srv2 = factory(name="arch_phone_ai")
    c = srv2.client
    q = c.post("/api/ingress/qq", {"text": "秘密消息：晚上一起吃饭", "user_id": "u_ai", "sender": "小林"})
    assert q["queued"] is True and q["reply"] == ""
    observer = c.get("/api/phone")
    assert observer["held"] is False and observer["pending"] == 1
    assert observer["messages"] and observer["messages"][0]["content"] == "秘密消息：晚上一起吃饭"
    assert observer["view"] == "observer"
    ai = c.get("/api/phone", params={"view": "ai"})
    assert ai["view"] == "ai" and ai["held"] is False
    assert ai["messages"] == [] and ai["pending"] is None and ai["unanswered"] is None and ai["total"] is None
    assert ai["unread"] == 0 and ai["state"] == {"screen": "off", "unread": 0}
    assert "秘密消息" not in json.dumps(ai, ensure_ascii=False)
    assert "小林" not in json.dumps(ai, ensure_ascii=False)
    # Timeline AI view hides phone-gated events/content while not held; observer sees them.
    obs_tl = c.get("/api/timeline", params={"thread_id": q["thread_id"], "limit": 100})
    assert any(e["topic"] == "ingress_received" for e in obs_tl["items"])
    assert "秘密消息" in json.dumps(obs_tl, ensure_ascii=False)
    ai_tl = c.get("/api/timeline", params={"thread_id": q["thread_id"], "limit": 100, "view": "ai"})
    assert ai_tl["view"] == "ai" and ai_tl.get("gated") == "phone"
    assert not any(e["topic"].startswith("phone_message") for e in ai_tl["items"])
    assert not any(e["topic"] == "ingress_received" for e in ai_tl["items"])
    assert "秘密消息" not in json.dumps(ai_tl, ensure_ascii=False)
    assert "小林" not in json.dumps(ai_tl, ensure_ascii=False)
    c.post("/api/world/act", {"intent": "take", "target": "phone"})
    # Held: AI timeline can see the delivered phone message events again.
    held_tl = c.get("/api/timeline", params={"thread_id": q["thread_id"], "limit": 100, "view": "ai"})
    assert "秘密消息" in json.dumps(held_tl, ensure_ascii=False)
    assert any(e["topic"] == "phone_message_delivered" for e in held_tl["items"])
    held_ai = c.get("/api/phone", params={"view": "ai"})
    assert held_ai["held"] is True and held_ai["view"] == "ai"
    assert held_ai["messages"][0]["content"] == "秘密消息：晚上一起吃饭"
    # take phone delivered the queued message: pending=0, unanswered=1, total=1.
    assert held_ai["pending"] == 0 and held_ai["unanswered"] == 1 and held_ai["total"] == 1
    # put phone back -> AI view masked again; the observer still sees the delivered
    # message (already-delivered messages stay delivered), and a NEW external message
    # queues again while the phone is on the desk.
    c.post("/api/world/act", {"intent": "put", "target": "phone", "params": {"container": "desk"}})
    ai2 = c.get("/api/phone", params={"view": "ai"})
    assert ai2["held"] is False and ai2["messages"] == [] and ai2["pending"] is None
    assert "秘密消息" not in json.dumps(ai2, ensure_ascii=False)
    obs2 = c.get("/api/phone")
    assert obs2["held"] is False and obs2["pending"] == 0
    assert any(m["content"] == "秘密消息：晚上一起吃饭" for m in obs2["messages"])
    q2 = c.post("/api/ingress/qq", {"text": "新消息：到家了吗", "user_id": "u_ai2", "sender": "阿青"})
    assert q2["queued"] is True and q2["reply"] == ""
    ai3 = c.get("/api/phone", params={"view": "ai"})
    assert ai3["messages"] == [] and ai3["pending"] is None
    assert "新消息" not in json.dumps(ai3, ensure_ascii=False) and "阿青" not in json.dumps(ai3, ensure_ascii=False)
    obs3 = c.get("/api/phone")
    assert obs3["pending"] == 1 and any(m["content"] == "新消息：到家了吗" for m in obs3["messages"])
    # phone_look / phone_reply require the phone in hand.
    assert c.post_response("/api/world/act", {"intent": "phone_look", "target": "phone"}).json["ok"] is False


def test_security_headers_and_payload_limit(factory):
    srv = factory(name="arch_headers")
    base = srv.base_url
    r = requests.get(base + "/api/state", timeout=10)
    assert r.status_code == 200
    assert r.headers.get("X-Content-Type-Options") == "nosniff"
    assert r.headers.get("X-Frame-Options") == "DENY"
    assert r.headers.get("Referrer-Policy") == "no-referrer"
    assert "camera=()" in (r.headers.get("Permissions-Policy") or "")
    # 4 MiB payload limit keeps the JSON error contract (instead of a bare 413).
    too_big = b'{"text":"' + b"x" * (4 * 1024 * 1024 + 2048) + b'"}'
    big = requests.post(base + "/api/chat", data=too_big, headers={"Content-Type": "application/json"}, timeout=20)
    assert big.status_code == 413, (big.status_code, big.text[:300])
    body = big.json()
    assert body.get("ok") is False and body.get("code") == "payload_too_large", body
