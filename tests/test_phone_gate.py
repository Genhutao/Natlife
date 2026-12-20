"""Phone-gated external inbox regression tests.

Requirement: real external messages (QQ/Bilibili/WeChat/Telegram/Discord/Slack/SMS/
group...) must NOT be injected directly into the AI's context or trigger a reply.
They land on the phone inbox first; the AI only sees them / triggers a turn after
it has the phone (``take phone`` / ``phone_look``). Phone actions require the phone
in hand; putting it back re-queues external messages; replies go through
``phone_reply`` -> Outbox (or model outbox) to the right platform/sender.
Analogously, unnoted external observations only enter context after ``look``.
"""

from __future__ import annotations

import json

import pytest

from galaxy_test_servers import ServerFactory, write_mock_script  # noqa: F401


@pytest.fixture(scope="module")
def factory():
    f = ServerFactory()
    try:
        yield f
    finally:
        f.close()


def _chat(c, text, thread_id=None, **extra):
    body = {"text": text, **extra}
    if thread_id:
        body["thread_id"] = thread_id
    return c.post("/api/chat", json=body)


def _take_phone(c, thread_id=None):
    body = {"intent": "take", "target": "phone"}
    if thread_id:
        body["thread_id"] = thread_id
    return c.post("/api/world/act", json=body)


def test_external_messages_queue_on_phone_and_stay_invisible_until_phone_taken(factory):
    srv = factory(name="phone_queue")
    c = srv.client
    t = c.post("/api/threads", json={"title": "手机门控"})
    tid = t["thread"]["id"]

    # QQ + Bilibili messages arrive while the phone is on the desk.
    q1 = c.post("/api/ingress/qq", json={
        "text": "今晚来吃饭吗？", "user_id": "u_lin", "sender": "小林", "channel": "room-1",
        "message_id": "qq-1001",
    })
    assert q1["ok"] is True and q1["queued"] is True and q1["triggered"] is False
    assert q1["gated"] == "phone"
    assert q1["reply"] == "" and q1["speech"] == ""
    assert q1["message_id"].startswith("pmsg_")
    assert q1["phone"]["held"] is False and q1["phone"]["pending"] == 1
    assert q1["phone"]["location"] == "desk"
    qtid = q1["thread_id"]

    q2 = c.post("/api/ingress/bilibili", json={
        "text": "你关注的 UP 主更新了", "user_id": "u_bili", "sender": "B站", "channel": "notify",
        "kind": "notification",
    })
    assert q2["queued"] is True and q2["gated"] == "phone"
    btid = q2["thread_id"]

    # No AI turn happened: only system/phone events, no user_message/assistant_message.
    for tid_ in (qtid, btid):
        evs = c.get("/api/events", params={"thread_id": tid_, "limit": 100})["events"]
        topics = [e["topic"] for e in evs]
        assert "assistant_message" not in topics
        assert "user_message" not in topics, "queued external messages must not become user turns"
        assert "phone_message_received" in topics
        assert "ingress_received" in topics
        ing = next(e for e in evs if e["topic"] == "ingress_received")
        assert ing["payload"]["queued"] is True and ing["payload"]["gated"] == "phone"
    # No assistant reply anywhere / no provider call recorded as chat_completed.
    all_events = c.get("/api/events", params={"limit": 200})["events"]
    assert not any(e["topic"] == "chat_completed" for e in all_events)
    assert not any(e["topic"] == "assistant_message" for e in all_events)

    # Phone state: unread=2, screen still home; inbox endpoint lists pending messages.
    w = c.get("/api/world")
    phone = next(o for o in w["objects"] if o["id"] == "phone")
    assert phone["location"] == "desk"
    assert phone["state"]["unread"] == 2
    assert w["phone"]["pending"] == 2 and len(w["phone"]["messages"]) == 2
    inbox = c.get("/api/phone")
    assert inbox["ok"] is True and inbox["pending"] == 2 and inbox["unanswered"] == 0
    assert inbox["held"] is False
    assert {m["platform"] for m in inbox["messages"]} == {"qq", "bilibili"}
    assert inbox["messages"][0]["status"] == "pending"

    # Prompt/context while phone is NOT held must not leak message content, unread
    # count, or the fact that messages exist; world prompt masks the phone state.
    ctx = c.post("/api/context", json={"text": "刚才有人找我吗？", "thread_id": tid})
    sys = ctx["system"]
    assert "今晚来吃饭吗" not in sys
    assert "UP 主更新" not in sys
    assert "手机在desk（未拿在手上）" in sys
    assert "没拿到手机时你看不到消息内容" in sys
    assert "phone(手机)@desk" in sys
    assert '"unread":0' in sys and "[未拿在手上]" in sys
    assert "设备/感知门控" in sys
    assert "phone" in [s["name"] for s in ctx["sections"]]
    assert ctx["phone"]["held"] is False
    assert ctx["phone"]["messages"] == [] and ctx["phone"]["pending"] is None

    # phone_look / phone_reply fail before the phone is in hand.
    look_fail = c.post("/api/world/act", json={"intent": "phone_look", "thread_id": tid})
    assert look_fail["ok"] is False and "held" in look_fail["error"].lower()
    reply_fail = c.post("/api/world/act", json={
        "intent": "phone_reply", "target": "phone", "params": {"content": "没拿手机"}, "thread_id": tid,
    })
    assert reply_fail["ok"] is False and "held" in reply_fail["error"].lower()

    # Taking the phone reveals/delivers the queued messages.
    take = _take_phone(c, tid)
    assert take["ok"] is True
    assert take["effects"]["location"] == "held"
    assert take["effects"]["delivered"] == 2
    assert len(take["effects"]["message_ids"]) == 2
    assert "有 2 条新消息" in take["observation"]
    w = c.get("/api/world")
    phone = next(o for o in w["objects"] if o["id"] == "phone")
    assert phone["location"] == "held" and phone["state"]["screen"] == "on"
    assert phone["state"]["unread"] == 0
    inbox = c.get("/api/phone")
    assert inbox["pending"] == 0 and inbox["unanswered"] == 2
    assert all(m["status"] == "delivered" for m in inbox["messages"])

    # Delivery appends phone_message_delivered + user_message (formatted with platform/sender).
    evs = c.get("/api/events", params={"thread_id": qtid, "limit": 100})["events"]
    delivered = [e for e in evs if e["topic"] == "phone_message_delivered"]
    assert len(delivered) == 1 and delivered[0]["payload"]["trigger"] == "take_phone"
    ums = [e for e in evs if e["topic"] == "user_message"]
    assert len(ums) == 1
    assert ums[0]["payload"]["source"] == "phone"
    assert ums[0]["payload"]["text"] == "[qq 小林] 今晚来吃饭吗？"
    assert ums[0]["payload"]["phone_message_id"] == q1["message_id"]

    # Prompt while phone is held now contains the actual messages and reply guidance.
    ctx = c.post("/api/context", json={"text": "谁找我？", "thread_id": qtid})
    sys = ctx["system"]
    assert "手机在手上（held）" in sys
    assert "今晚来吃饭吗" in sys
    assert "UP 主更新" in sys
    assert "phone_reply" in sys and "Outbox" in sys
    assert ctx["phone"]["held"] is True
    assert ctx["phone"]["unanswered"] == 2
    msgs = {m["id"]: m for m in ctx["phone"]["messages"]}
    assert q1["message_id"] in msgs and q2["message_id"] in msgs
    assert msgs[q1["message_id"]]["content"] == "今晚来吃饭吗？"
    # World prompt no longer masks the held phone.
    assert "[未拿在手上]" not in sys

    # Putting the phone back re-queues external messages (invisible again).
    put = c.post("/api/world/act", json={
        "intent": "put", "target": "phone", "params": {"container": "desk"}, "thread_id": tid,
    })
    assert put["ok"] is True and put["effects"]["location"] == "desk"
    assert put["effects"]["screen"] == "home"
    assert "放回了书桌" in put["observation"]
    q3 = c.post("/api/ingress/qq", json={"text": "第二条QQ", "user_id": "u_lin", "sender": "小林", "channel": "room-1"})
    assert q3["queued"] is True and q3["triggered"] is False
    assert q3["phone"]["pending"] == 1
    ctx = c.post("/api/context", json={"text": "还有消息吗", "thread_id": tid})
    assert "第二条QQ" not in ctx["system"]
    assert "手机在desk（未拿在手上）" in ctx["system"]
    look_fail2 = c.post("/api/world/act", json={"intent": "phone_look", "thread_id": tid})
    assert look_fail2["ok"] is False


def test_phone_held_external_ingress_triggers_ai_and_auto_outbox(factory):
    srv = factory(name="phone_trigger", script=[
        {"speech": "收到，我这就回他。", "actions": []},
    ])
    c = srv.client
    take = _take_phone(c)
    assert take["ok"] is True
    r = c.post("/api/ingress/qq", json={
        "text": "在吗？看到回我", "user_id": "u_wang", "sender": "小王", "channel": "room-2",
        "auto_outbox": True, "provider": "mock",
    })
    assert r["ok"] is True and r["queued"] is False and r["triggered"] is True
    assert r["gated"] == "phone"
    assert r["message_id"].startswith("pmsg_")
    assert r["speech"] == "收到，我这就回他。"
    assert r["thread_id"].startswith("thr_qq_")
    # auto_outbox routes the speech to qq/user_id.
    assert len(r["outbox"]) == 1
    o = r["outbox"][0]
    assert o["target"]["channel"] == "qq" and o["target"]["to"] == "u_wang"
    assert o["content"] == "收到，我这就回他。" and o["status"] == "pending"
    # Triggered turn has user_message (formatted), assistant_message, phone delivered.
    evs = c.get("/api/events", params={"thread_id": r["thread_id"], "limit": 100})["events"]
    topics = [e["topic"] for e in evs]
    assert "phone_message_delivered" in topics
    assert "user_message" in topics and "assistant_message" in topics
    um = next(e for e in evs if e["topic"] == "user_message")
    assert um["payload"]["text"] == "[qq 小王] 在吗？看到回我"
    assert um["payload"]["source"] == "phone"
    delivered = next(e for e in evs if e["topic"] == "phone_message_delivered")
    assert delivered["payload"]["trigger"] == "ingress_trigger"
    inbox = c.get("/api/phone", params={"thread_id": r["thread_id"]})
    assert inbox["unanswered"] == 1
    msg = inbox["messages"][0]
    assert msg["status"] == "delivered" and msg["sender"] == "小王"
    # The prompt for that turn carried the phone section with the message.
    prep = c.post("/api/context", json={"text": "在吗？看到回我", "thread_id": r["thread_id"]})
    assert "在吗？看到回我" in prep["system"] and "手机在手上（held）" in prep["system"]


def test_phone_reply_action_routes_to_platform_and_marks_replied(factory):
    srv = factory(name="phone_reply_ai", script=[
        {"speech": "我回他了。", "actions": [
            {"intent": "phone_reply", "target": "phone",
             "params": {"content": "今晚不去了，改天约"}},
        ]},
        {"speech": "收到B站通知。", "actions": [
            {"intent": "phone_reply", "target": "phone",
             "params": {"content": "收到B站通知"}},
        ]},
    ])
    c = srv.client
    # 1) QQ message queues while phone on desk; take phone; AI replies via phone_reply.
    q = c.post("/api/ingress/qq", json={"text": "今晚来吃饭吗？", "user_id": "u_lin", "sender": "小林", "channel": "room-1"})
    assert q["queued"] is True
    assert _take_phone(c)["ok"] is True
    r = _chat(c, "帮我回复小林，说今晚不去了，改天约。")
    assert r["speech"] == "我回他了。"
    ar = r["action_results"][0]
    assert ar["intent"] == "phone_reply" and ar["ok"] is True
    eff = ar["effects"]
    assert eff["reply_queued"] is True and eff["channel"] == "qq" and eff["to"] == "u_lin"
    assert eff["content"] == "今晚不去了，改天约"
    oid = eff["outbox_id"]
    # phone_reply enqueues an Outbox item routed to qq/u_lin; chat response exposes it.
    out = c.get(f"/api/outbox/{oid}")["item"]
    assert out["target"]["channel"] == "qq" and out["target"]["to"] == "u_lin"
    assert out["content"] == "今晚不去了，改天约" and out["status"] == "pending"
    assert any(o["id"] == oid for o in r["outbox"]), "phone_reply outbox item should be surfaced in chat response"
    # Message is marked replied; phone screen=chat; last_reply set.
    inbox = c.get("/api/phone", params={"thread_id": q["thread_id"]})
    msg = inbox["messages"][0]
    assert msg["status"] == "replied" and msg["reply_outbox_id"] == oid
    assert inbox["state"]["last_reply"] == "今晚不去了，改天约"
    assert inbox["state"]["screen"] == "chat"
    assert inbox["unanswered"] == 0
    evs = c.get("/api/events", params={"limit": 200})["events"]
    assert any(e["topic"] == "outbox_enqueued" and e["payload"].get("origin") == "phone_reply"
               for e in evs)

    # 2) Phone is held: a Bilibili message triggers an AI turn; phone_reply (no
    #    message_id) replies to the latest delivered message -> bilibili/u_bili.
    b = c.post("/api/ingress/bilibili", json={
        "text": "你关注的 UP 主更新了", "user_id": "u_bili", "sender": "B站", "channel": "notify",
    })
    assert b["triggered"] is True and b["queued"] is False and b["speech"] == "收到B站通知。"
    ar2 = b["action_results"][0]
    assert ar2["intent"] == "phone_reply" and ar2["ok"] is True
    eff2 = ar2["effects"]
    assert eff2["channel"] == "bilibili" and eff2["to"] == "u_bili"
    assert eff2["message_id"] == b["message_id"]
    inbox = c.get("/api/phone")
    by_id = {m["id"]: m for m in inbox["messages"]}
    assert by_id[b["message_id"]]["status"] == "replied"
    out2 = c.get(f"/api/outbox/{eff2['outbox_id']}")["item"]
    assert out2["target"]["channel"] == "bilibili" and out2["target"]["to"] == "u_bili"

    # 3) Message-specific reply: queue two more while phone is on the desk, take
    #    phone, then reply to a specific message by id.
    c.post("/api/world/act", json={"intent": "put", "target": "phone", "params": {"container": "desk"}})
    m1 = c.post("/api/ingress/qq", json={"text": "消息一", "user_id": "u_a", "sender": "A", "channel": "r1"})
    m2 = c.post("/api/ingress/qq", json={"text": "消息二", "user_id": "u_b", "sender": "B", "channel": "r2"})
    assert m1["queued"] is True and m2["queued"] is True
    assert _take_phone(c)["ok"] is True
    r2 = c.post("/api/world/act", json={
        "intent": "phone_reply", "target": "phone",
        "params": {"content": "只回消息一", "message_id": m1["message_id"]},
    })
    assert r2["ok"] is True
    assert r2["effects"]["channel"] == "qq" and r2["effects"]["to"] == "u_a"
    assert r2["effects"]["message_id"] == m1["message_id"]
    by_id = {m["id"]: m for m in c.get("/api/phone")["messages"]}
    assert by_id[m1["message_id"]]["status"] == "replied"
    assert by_id[m2["message_id"]]["status"] == "delivered"  # second still awaiting reply
    out3 = c.get(f"/api/outbox/{r2['effects']['outbox_id']}")["item"]
    assert out3["target"]["channel"] == "qq" and out3["target"]["to"] == "u_a"


def test_auto_outbox_does_not_duplicate_phone_reply(factory):
    srv = factory(name="phone_dedupe", script=[
        {"speech": "已经回他了。", "actions": [
            {"intent": "phone_reply", "target": "phone", "params": {"content": "好，我晚点到"}},
        ]},
    ])
    c = srv.client
    assert _take_phone(c)["ok"] is True
    r = c.post("/api/ingress/qq", json={
        "text": "今晚来吗？", "user_id": "u_dup", "sender": "小赵", "channel": "room-3",
        "auto_outbox": True, "auto_deliver": True, "provider": "mock",
    })
    assert r["triggered"] is True and r["speech"] == "已经回他了。"
    # Only the phone_reply outbox item is sent; the meta speech must not be auto-enqueued too.
    assert len(r["outbox"]) == 1, r["outbox"]
    o = r["outbox"][0]
    assert o["content"] == "好，我晚点到"
    assert o["target"]["channel"] == "qq" and o["target"]["to"] == "u_dup"
    assert o["status"] == "sent" and o["receipt"].get("delivered_by") == "ingress"
    evs = c.get("/api/events", params={"thread_id": r["thread_id"], "limit": 100})["events"]
    assert len([e for e in evs if e["topic"] == "outbox_enqueued"]) == 1
    assert len([e for e in evs if e["topic"] == "outbox_delivered"]) == 1
    assert not any("已经回他了" in json.dumps(e["payload"], ensure_ascii=False)
                   for e in evs if e["topic"] in ("outbox_enqueued", "outbox_delivered"))


def test_direct_generic_ingress_stays_immediate(factory):
    srv = factory(name="phone_direct", script=[{"speech": "直接回复", "actions": []}])
    c = srv.client
    r = c.post("/api/ingress/generic", json={"text": "直接消息", "user_id": "u1", "channel": "c1", "provider": "mock"})
    assert r["ok"] is True and r["queued"] is False and r["triggered"] is True
    assert r["gated"] == "direct"
    assert r["speech"] == "直接回复"
    assert "message_id" not in r
    inbox = c.get("/api/phone")
    assert inbox["total"] == 0, "direct generic ingress must not land on the phone"
    # Web chat is also direct.
    w = _chat(c, "网页直接聊天")
    assert w["speech"]


def test_unnoted_external_observation_only_visible_after_look(factory):
    srv = factory(name="phone_look", script=[{"speech": "我看看四周。", "actions": [{"intent": "look", "target": "room"}]}])
    c = srv.client
    tid = c.post("/api/threads", json={"title": "感知门控"})["thread"]["id"]
    obs = c.post("/api/ext/world", json={
        "source": "sensor", "kind": "observation", "text": "门外传来敲门声", "thread_id": tid,
        "noticed": False,
    })
    assert obs["ok"] is True
    row = obs["observation"]
    assert row["noticed"] is False
    # Raw world projection still records the observation (noticed=false), but the
    # AI prompt hides it until a look action marks it noticed.
    w = c.get("/api/world")
    raw = next(o for o in w["observations"] if "敲门声" in o["text"])
    assert raw["noticed"] is False
    ctx = c.post("/api/context", json={"text": "外面有动静吗？", "thread_id": tid})
    assert "门外传来敲门声" not in ctx["system"]
    assert "最近观察" not in ctx["system"]
    # Look action marks unnoted observations noticed; prompt now includes it.
    r = _chat(c, "我看看四周。", tid)
    assert r["action_results"][0]["intent"] == "look" and r["action_results"][0]["ok"] is True
    assert r["action_results"][0]["effects"]["looked"] is True
    assert r["action_results"][0]["effects"]["noticed_observations"] >= 1
    ctx2 = c.post("/api/context", json={"text": "外面有动静吗？", "thread_id": tid})
    assert "门外传来敲门声" in ctx2["system"]
    # A normal (noticed default true) observation remains immediately visible.
    c.post("/api/ext/world", json={"source": "sensor", "kind": "observation", "text": "窗外下雨了", "thread_id": tid})
    ctx3 = c.post("/api/context", json={"text": "天气", "thread_id": tid})
    assert "窗外下雨了" in ctx3["system"]
