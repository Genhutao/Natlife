"""Layered consciousness / maintenance / execution world tests.

The layered mode separates:
- 意识层 (consciousness): no tools; outputs 想 (thought) + 做 (doing) + optional speech;
- 维护层 (maintenance/action): owns tools, registers scene props on demand, maintains
  agent position/body/phone screen, and enforces action continuity;
- 环境上下文: a dedicated surroundings prompt section (fixed anchors + dynamic state).

Legacy mode stays the default (`layered` unset / config off) so existing contracts
remain intact; layered mode is enabled per request (`layered:true` / `mode:"layered"`)
or globally (`GALAXY_LAYERED_MIND=1`).
"""

from __future__ import annotations

import json

import pytest

from galaxy_test_servers import ServerFactory, write_mock_script


@pytest.fixture(scope="module")
def factory():
    f = ServerFactory()
    try:
        yield f
    finally:
        f.close()


def _layered_server(factory, name, script, env=None, tmp_path=None):
    path = tmp_path / f"{name}.json"
    write_mock_script(path, script)
    e = {
        "GALAXY_MOCK_SCRIPT": str(path),
        # Deterministic in-world clock + no random night wake for the layered
        # contract tests (time/standby have their own dedicated tests).
        "GALAXY_CLOCK_START": "2026-12-21 22:30",
        "GALAXY_STANDBY_THUNDER_PROB": "0",
        "GALAXY_STANDBY_MESSAGE_PROB": "0",
        "GALAXY_STANDBY_INSOMNIA_PROB": "0",
    }
    if env:
        e.update(env)
    return factory(name=name, env=e)


def _chat(c, text, tid=None, **kw):
    body = {"text": text, "provider": "mock", "layered": True, **kw}
    if tid:
        body["thread_id"] = tid
    return c.post("/api/chat", body)


def _act(c, doing=None, **kw):
    body = dict(kw)
    if doing is not None:
        body["doing"] = doing
    return c.post("/api/maintenance/act", body)


def _events(c, thread_id=""):
    params = {"limit": 200}
    if thread_id:
        params["thread_id"] = thread_id
    return c.get("/api/events", params=params)["events"]


def _timeline(c, thread_id=""):
    params = {"limit": 200}
    if thread_id:
        params["thread_id"] = thread_id
    return c.get("/api/timeline", params=params)["items"]


def test_environment_fixed_dynamic_tools_and_state(factory):
    srv = factory(name="layer_env")
    c = srv.client
    env = c.get("/api/environment")
    assert env["ok"] is True
    assert env["position"]["scene"] == "home" and env["position"]["location"] == "room"
    assert "家：" in env["fixed"]["layout"] and "玄关" in env["fixed"]["layout"]
    anchor_ids = {a["id"] for a in env["fixed"]["anchors"]}
    assert {"door", "shoe_rack", "shoes", "sink", "mirror", "toothbrush", "towel", "dining_table", "bowl", "chopsticks"} <= anchor_ids
    assert {"desk", "bed", "phone", "book"} <= anchor_ids
    body = env["dynamic"]["body"]
    assert body["shoes_on"] is False and body["face_washed"] is False and body["teeth_brushed"] is False
    assert body["door_open"] is False and body["in_bed"] is False
    assert env["dynamic"]["phone"]["held"] is False
    assert "未拿在手上" in env["dynamic"]["phone"]["screen_text"]
    assert env["summary"]
    # Fixed anchors are materialized as props; world objects are merged into anchors.
    prop_ids = {p["id"] for p in env["props"]}
    assert {"door", "sink", "toothbrush", "shoes"} <= prop_ids
    assert all(p["fixed"] for p in env["props"])

    tools = c.get("/api/maintenance/tools")
    assert tools["ok"] is True
    names = {t["name"] for t in tools["tools"]}
    assert {"walk_road", "sleep", "use_phone", "take_phone", "eat", "wash_face", "brush_teeth",
            "put_on_shoes", "take_off_shoes", "open_door", "close_door", "go_out", "go_home",
            "register_prop", "send_message"} <= names
    assert "意识层" in tools["note"]

    state = c.get("/api/state")
    assert "environment" in state
    assert state["environment"]["position"]["scene"] == "home"


def test_layered_thought_doing_phone_screen_and_eating(factory, tmp_path):
    script = [
        {"thought": "我想看手机，看完手机吃个饭", "doing": "拿起手机", "speech": "我先看下手机。"},
        {"thought": "看看谁发消息了", "doing": "看手机", "speech": ""},
        {"thought": "看完了，去吃饭", "doing": "吃个饭", "speech": ""},
        {"thought": "回他一句", "doing": "回复他：好，晚上见", "speech": ""},
    ]
    srv = _layered_server(factory, "layer_phone", script, tmp_path=tmp_path)
    c = srv.client
    tid = c.post("/api/threads", {"title": "分层手机"})["thread"]["id"]
    q = c.post("/api/ingress/qq", {"text": "今晚一起吃饭吗？", "user_id": "u_layer", "sender": "小林"})
    assert q["queued"] is True

    r1 = _chat(c, "我想看手机，看完手机吃个饭", tid)
    assert r1["layered"] is True
    assert r1["thought"] == "我想看手机，看完手机吃个饭"
    assert r1["doing"] == "拿起手机"
    assert r1["speech"] == "我先看下手机。"
    assert [(a["intent"], a["tool"]) for a in r1["actions"]] == [("take", "take_phone")]
    assert r1["blocked"] is False and r1["world_update"]
    assert "拿到了手机" in r1["world_update"]
    env = c.get("/api/environment")
    assert env["dynamic"]["phone"]["held"] is True
    e = r1["environment"]
    assert e["position"]["scene"] == "home" and e["position"]["location"] == "room"
    assert e["dynamic"]["phone"]["held"] is True

    # 看手机: maintenance takes/looks at phone, updates its screen to chat with
    # the delivered QQ message; world_update is the visible result when speech empty.
    r2 = _chat(c, "看看手机", tid)
    assert r2["doing"] == "看手机"
    assert r2["speech"] and "手机屏幕" in r2["speech"]
    assert "聊天" in r2["speech"] and "小林" in r2["speech"]
    env = c.get("/api/environment")
    phone = env["dynamic"]["phone"]
    assert phone["screen"] == "chat" and "qq" in phone["app"] and "小林" in phone["app"]
    assert any("今晚一起吃饭吗" in line for line in phone["screen_lines"])
    assert env["dynamic"]["body"]["holding"] == "phone"
    # Observer/AI phone endpoints agree: message was delivered (held).
    obs = c.get("/api/phone")
    assert obs["held"] is True and obs["pending"] == 0 and obs["unanswered"] == 1

    # 吃个饭: moves to kitchen, cooks/eats, sets ate; environment reflects position.
    r3 = _chat(c, "去吃饭", tid)
    assert r3["doing"] == "吃个饭"
    assert r3["blocked"] is False
    assert any(a["tool"] == "eat" for a in r3["actions"])
    env = c.get("/api/environment")
    assert env["position"]["location"] == "kitchen"
    assert env["dynamic"]["body"]["ate"] is True
    assert "餐桌" in r3["world_update"] or "吃了" in r3["world_update"]

    # 回复他：phone_reply → Outbox; screen title refreshes to 0 pending.
    r4 = _chat(c, "回他一句", tid)
    assert r4["blocked"] is False
    assert any(a["intent"] == "phone_reply" for a in r4["actions"])
    outbox = c.get("/api/outbox", params={"limit": 10})["items"]
    assert any(i["target"].get("channel") == "qq" and i["target"].get("to") == "u_layer"
               and i["content"] == "好，晚上见" for i in outbox), outbox
    phone = c.get("/api/environment")["dynamic"]["phone"]
    assert "0 条待处理" in phone["screen_text"]


def test_layered_walk_registers_street_props_and_continuity(factory, tmp_path):
    script = [
        {"thought": "吃饱了，想出门走走", "doing": "走在路上", "speech": "出去走走。"},
        {"thought": "天晚了，该睡觉了", "doing": "睡觉", "speech": "晚安。"},
        {"thought": "先回家再说", "doing": "回家", "speech": ""},
        {"thought": "该睡了", "doing": "睡觉", "speech": ""},
    ]
    srv = _layered_server(factory, "layer_walk", script, tmp_path=tmp_path)
    c = srv.client
    tid = c.post("/api/threads", {"title": "出门与睡觉"})["thread"]["id"]

    r1 = _chat(c, "出去走走", tid)
    assert r1["blocked"] is False
    tools = [a["tool"] for a in r1["actions"]]
    assert tools == ["put_on_shoes", "open_door", "go_out", "walk_road"], tools
    env = c.get("/api/environment")
    assert env["position"]["scene"] == "street" and env["position"]["location"] == "road"
    props = {p["id"]: p for p in env["props"]}
    # Walking on the road dynamically registered the street props.
    assert {"road", "sidewalk", "utility_pole_1", "utility_pole_2", "streetlight_1", "crosswalk", "curb"} <= set(props)
    assert props["utility_pole_1"]["kind"] == "infrastructure" and props["utility_pole_1"]["fixed"] is True
    assert "电线杆" in r1["world_update"] and "路面" in r1["world_update"]
    evs = c.get("/api/events", params={"thread_id": tid, "limit": 200})["events"]
    prop_ev = [e for e in evs if e["topic"] == "prop_registered"]
    assert prop_ev and any(p["id"] == "road" for p in prop_ev[-1]["payload"]["props"])
    tl = c.get("/api/timeline", params={"thread_id": tid, "limit": 200})["items"]
    assert any(e["topic"] == "prop_registered" and e["epistemic"] == "observed" for e in tl)

    # At the street, "睡觉" is blocked with a scene description; nothing changes.
    before = c.get("/api/environment")
    r2 = _chat(c, "睡觉", tid)
    assert r2["blocked"] is True and r2["ok"] is True
    assert set(r2["missing"]) == {"回家", "换鞋", "洗脸", "刷牙", "走到卧室床边"}
    assert "还在街上" in r2["scene_description"] or "还在街上" in r2["world_update"]
    assert "还没进" in r2["scene_description"] or "还没换鞋" in r2["scene_description"]
    assert r2["actions"] == [] and r2["action_results"][0]["status"] == "blocked"
    after = c.get("/api/environment")
    assert after["position"] == before["position"]
    assert after["dynamic"]["body"]["in_bed"] is False
    assert after["dynamic"]["body"]["shoes_on"] is True

    # 回家: closes the door, takes off shoes; now at the door.
    r3 = _chat(c, "先回家", tid)
    assert r3["blocked"] is False
    assert [a["tool"] for a in r3["actions"]] == ["go_home", "close_door", "take_off_shoes"]
    env = c.get("/api/environment")
    assert env["position"] == {"scene": "home", "scene_name": "家", "location": "door", "place": "玄关/门口"}
    assert env["dynamic"]["body"]["shoes_on"] is False and env["dynamic"]["body"]["door_open"] is False

    # At the door with shoes off, sleep is still blocked (face/teeth/bedroom missing).
    r4 = _chat(c, "该睡了", tid)
    assert r4["blocked"] is True
    assert "换鞋" not in r4["missing"], r4["missing"]
    assert {"洗脸", "刷牙", "走到卧室床边"} <= set(r4["missing"])
    assert "还没" in r4["scene_description"] and "不能直接躺下睡觉" in r4["scene_description"]

    # Complete the coherent sequence: wash face / brush teeth / go to bedroom.
    for doing in ("洗脸", "刷牙", "去卧室"):
        res = _act(c, doing)
        assert res["ok"] is True, res
    env = c.get("/api/environment")
    assert env["position"]["location"] == "bedroom"
    assert env["dynamic"]["body"]["face_washed"] is True and env["dynamic"]["body"]["teeth_brushed"] is True


def test_layered_door_to_sleep_is_blocked_with_scene_description(factory, tmp_path):
    script = [{"thought": "直接睡吧", "doing": "睡觉", "speech": "晚安。"}]
    srv = _layered_server(factory, "layer_block", script, tmp_path=tmp_path)
    c = srv.client
    tid = c.post("/api/threads", {"title": "门口睡觉拦截"})["thread"]["id"]
    # Put on shoes and stand at the door: the classic "at the door → instantly asleep".
    assert _act(c, "穿鞋")["ok"] is True
    assert _act(c, "去门口")["ok"] is True
    before = c.get("/api/environment")
    r = _chat(c, "我睡了", tid)
    assert r["blocked"] is True
    assert r["actions"] == []
    assert set(r["missing"]) == {"换鞋", "洗脸", "刷牙", "走到卧室床边"}
    desc = r["scene_description"]
    assert desc and "还没换鞋、洗脸刷牙" in desc and "走进卧室" in desc
    assert "不能直接躺下睡觉" in desc
    # Blocked actions: the visible speech is the maintenance scene description (not
    # the consciousness's intended "晚安"); the original speech is preserved.
    assert r["speech"] == desc
    assert r["consciousness_speech"] == "晚安。"
    assert desc in r["world_update"]
    after = c.get("/api/environment")
    assert after["position"] == before["position"]
    assert after["dynamic"]["body"]["in_bed"] is False
    assert after["dynamic"]["body"]["shoes_on"] is True
    # No world action / no sleep executed; maintenance_result is pending/blocked.
    tl = c.get("/api/timeline", params={"thread_id": tid, "limit": 200})["items"]
    mrs = [e for e in tl if e["topic"] == "maintenance_result"]
    assert mrs and mrs[-1]["epistemic"] == "pending"
    assert mrs[-1]["state_delta"]["blocked"] is True
    assert any(e["topic"] == "maintenance_result" and e["epistemic"] == "pending" for e in tl)
    # A safe, coherent sequence then succeeds. The sleep turn hands control to
    # the maintenance layer's standby loop: the clock advances to next morning
    # 07:00 and the agent wakes naturally (outside events are tested separately).
    for doing in ("换鞋", "洗脸", "刷牙", "去卧室"):
        res = _act(c, doing)
        assert res["ok"] is True, (doing, res)
    slept = _act(c, "睡觉")
    assert slept["ok"] is True, slept
    assert slept["sleep"]["quality"] == "morning" and slept["sleep"]["woke_early"] is False
    assert "睡到早上 07:00" in slept["world_update"] and "自然醒" in slept["world_update"]
    env = c.get("/api/environment")
    assert env["position"]["location"] == "bedroom"
    assert env["dynamic"]["body"]["in_bed"] is False and env["dynamic"]["body"]["asleep"] is False
    assert env["dynamic"]["body"]["awake_reason"] == "morning"
    assert env["time"]["date"] == "2026-12-22" and env["time"]["time"] == "07:00"
    assert env["time"]["day"] == 2
    assert env["sleep"]["last"]["awake_reason"] == "morning"
    # Already out of bed in the morning: `起床` is a harmless noop.
    up = _act(c, "起床")
    assert up["ok"] is True and up["unhandled"] is False
    assert c.get("/api/environment")["dynamic"]["body"]["in_bed"] is False


def test_consciousness_has_no_tools_and_prompt_contract(factory, tmp_path):
    script = [{
        "thought": "我想拿手机，但意识层不该直接动工具",
        "doing": "看看四周",
        "speech": "我先看看周围。",
        # A misbehaving consciousness emits tool-like fields: they must be ignored.
        "actions": [{"intent": "take", "target": "phone"}],
        "outbox": [{"channel": "web", "to": "user", "content": "不应发送"}],
        "state_updates": [{"group": "temperament", "field": "mood", "value": 0.9}],
        "internal_notes": "意识层越权测试",
    }]
    srv = _layered_server(factory, "layer_notools", script, tmp_path=tmp_path)
    c = srv.client
    tid = c.post("/api/threads", {"title": "意识层无工具"})["thread"]["id"]
    r = _chat(c, "拿一下手机", tid)
    assert r["layered"] is True
    assert r["thought"].startswith("我想拿手机")
    assert r["doing"] == "看看四周"
    # Tool-like fields from the consciousness layer are ignored, with warnings.
    assert "consciousness_actions_ignored" in r["warnings"]
    assert "consciousness_outbox_ignored" in r["warnings"]
    assert "consciousness_state_updates_ignored" in r["warnings"]
    assert all(a.get("tool") != "take_phone" for a in r["actions"])
    assert r["actions"] and r["actions"][0]["intent"] == "look"
    assert c.get("/api/world")["objects"] and next(o for o in c.get("/api/world")["objects"] if o["id"] == "phone")["location"] == "desk"
    assert c.get("/api/outbox")["count"] == 0
    assert c.get("/api/persona")["profile"]["groups"]["temperament"]["mood"] == 0.0

    # Layered prompt: dedicated surroundings section (fixed + dynamic) + layered
    # contract (thought/doing, no tools); legacy prompt unchanged in structure.
    ctx = c.post("/api/context", {"text": "你现在想做什么", "layered": True})
    assert ctx["layered"] is True
    sys = ctx["system"]
    assert "## 周围环境（固定位置 + 动态变化）" in sys
    assert "【固定环境】" in sys and "【动态环境】" in sys
    assert "固定锚点" in sys and "手机" in sys and "门" in sys
    assert "thought（想" in sys and "doing（做" in sys
    assert "不要调用工具" in sys or "你没有工具" in sys
    assert "禁止输出 actions / outbox / state_updates" in sys
    assert "不能上一秒在门口/外面下一秒直接“睡觉”" in sys
    secs = {s["name"] for s in ctx["sections"]}
    assert {"surroundings", "output_contract"} <= secs
    contract = next(s for s in ctx["sections"] if s["name"] == "output_contract")
    assert contract["title"] == "分层输出契约"
    assert "thought" in contract["text"] and "doing" in contract["text"]
    # Legacy context keeps the legacy contract but still carries surroundings.
    lctx = c.post("/api/context", {"text": "普通模式"})
    assert lctx["layered"] is False
    lcontract = next(s for s in lctx["sections"] if s["name"] == "output_contract")
    assert lcontract["title"] == "输出契约"
    assert "actions (array)" in lcontract["text"]
    assert "## 周围环境（固定位置 + 动态变化）" in lctx["system"]


def test_layered_unhandled_and_dynamic_prop_registration(factory, tmp_path):
    script = [
        {"thought": "弹会儿琴", "doing": "弹一段钢琴", "speech": ""},
        {"thought": "带把伞", "doing": "注册道具：雨伞", "speech": ""},
    ]
    srv = _layered_server(factory, "layer_prop", script, tmp_path=tmp_path)
    c = srv.client
    tid = c.post("/api/threads", {"title": "未匹配与注册道具"})["thread"]["id"]
    r1 = _chat(c, "弹琴", tid)
    assert r1["layered"] is True
    assert r1["unhandled"] is True and r1["blocked"] is False
    assert r1["actions"] == []
    assert "没有匹配" in r1["world_update"] or "环境保持不变" in r1["world_update"]
    assert "maintenance_unhandled" in r1["warnings"]
    assert c.get("/api/environment")["position"]["location"] == "room"

    r2 = _chat(c, "带把伞", tid)
    assert r2["blocked"] is False and r2["unhandled"] is False
    assert any(a["tool"] == "register_prop" for a in r2["actions"])
    env = c.get("/api/environment")
    dyn = [p for p in env["props"] if not p["fixed"]]
    assert dyn and dyn[-1]["name"] == "雨伞" and dyn[-1]["fixed"] is False
    assert any("雨伞" in a for a in [x["name"] for x in env["dynamic"]["nearby"]])
    evs = c.get("/api/events", params={"thread_id": tid, "limit": 200})["events"]
    assert any(e["topic"] == "prop_registered" and any(p["name"] == "雨伞" for p in e["payload"]["props"]) for e in evs)
    tl = c.get("/api/timeline", params={"thread_id": tid, "limit": 200})["items"]
    assert any(e["topic"] == "mind_thought" and e["epistemic"] == "expressed" for e in tl)
    assert any(e["topic"] == "maintenance_result" and e["epistemic"] == "executed" for e in tl)


def test_neutral_answer_observation_doings_are_noop_not_messages(factory, tmp_path):
    """Real models often emit answer/stay/look-outside phrases for pure questions.

    They must be harmless noops (no movement, no message, no unhandled warning);
    only explicit message verbs or a "：" payload go through send_message.
    """
    script = [
        {"thought": "先回答用户", "doing": "回答用户", "speech": "现在是晚上十点半。"},
        {"thought": "待着回答", "doing": "待在房间里回答", "speech": ""},
        {"thought": "望向窗外", "doing": "望向窗外", "speech": ""},
        {"thought": "看看时间", "doing": "看一眼时间", "speech": ""},
        {"thought": "回复用户", "doing": "回复用户", "speech": ""},
        {"thought": "什么都不做", "doing": "noop", "speech": ""},
        {"thought": "给用户回一句", "doing": "回复用户：好的", "speech": ""},
    ]
    srv = _layered_server(factory, "layer_neutral", script, tmp_path=tmp_path)
    c = srv.client
    tid = c.post("/api/threads", {"title": "中性回答动作"})["thread"]["id"]
    before = c.get("/api/environment")
    expected_notes = [
        "你回应着，没有做改变环境的动作。",
        "你待在原地，没有走动。",
        "你望向窗外看了一会儿。",
        "你留意了一下时间，环境没有变化。",
        "你回应着，没有做改变环境的动作。",
        "你没有做改变环境的动作。",
    ]
    for i, note in enumerate(expected_notes):
        r = _chat(c, f"问题{i}", tid)
        assert r["layered"] is True
        assert r["blocked"] is False
        assert r["unhandled"] is False, (i, r["doing"], r["warnings"])
        assert r["world_update"] == note, (i, r["doing"], r["world_update"])
        assert [a["tool"] for a in r["actions"]] == ["noop"]
        assert r["action_results"][-1]["tool"] == "noop"
        env = c.get("/api/environment")
        assert env["position"] == before["position"] and env["time"]["now"] == before["time"]["now"]
    # No message was sent by any of the answer/stay phases.
    assert c.get("/api/outbox", params={"limit": 20})["items"] == []
    # A real "：" payload with a message verb does send (to the user by default).
    r = _chat(c, "回我一句", tid)
    assert r["unhandled"] is False
    assert any(a["tool"] == "send_message" for a in r["actions"])
    items = c.get("/api/outbox", params={"limit": 20})["items"]
    assert [(i["target"].get("channel"), i["target"].get("to"), i["content"]) for i in items] == [("web", "user", "好的")]


def test_layered_send_message_outbox_and_phone_reply(factory, tmp_path):
    script = [
        {"thought": "给小林说一声", "doing": "给小林发消息：我晚点到", "speech": ""},
        {"thought": "看手机回消息", "doing": "看手机", "speech": ""},
        {"thought": "回他好", "doing": "回复他：好，晚上见", "speech": ""},
    ]
    srv = _layered_server(factory, "layer_outbox", script, tmp_path=tmp_path)
    c = srv.client
    tid = c.post("/api/threads", {"title": "分层发消息"})["thread"]["id"]
    q = c.post("/api/ingress/qq", {"text": "今晚一起吃饭吗？", "user_id": "u_msg", "sender": "小林"})
    assert q["queued"] is True
    r1 = _chat(c, "给小林发消息", tid)
    assert r1["blocked"] is False
    assert any(a["tool"] == "send_message" for a in r1["actions"])
    items = c.get("/api/outbox", params={"limit": 10})["items"]
    assert any(i["target"].get("channel") == "web" and i["target"].get("to") == "小林" and i["content"] == "我晚点到" for i in items), items
    assert r1["outbox"], "maintenance outbox item should surface in chat response"
    # 看手机 → chat screen; 回复 → phone_reply → Outbox to qq/u_msg; screen refreshed.
    r2 = _chat(c, "看手机", tid)
    assert "聊天" in (r2["environment"]["dynamic"]["phone"]["screen_text"])
    r3 = _chat(c, "回他", tid)
    assert any(a["intent"] == "phone_reply" for a in r3["actions"])
    items = c.get("/api/outbox", params={"limit": 10})["items"]
    assert any(i["target"].get("channel") == "qq" and i["target"].get("to") == "u_msg" and i["content"] == "好，晚上见" for i in items), items
    env = c.get("/api/environment")
    assert env["dynamic"]["phone"]["screen"] == "chat"
    assert "0 条待处理" in env["dynamic"]["phone"]["screen_text"]


def test_layered_global_env_flag_and_reset(factory, tmp_path):
    script = [
        {"thought": "想喝口水", "doing": "去厨房", "speech": ""},
        {"thought": "看看四周", "doing": "环顾四周", "speech": ""},
    ]
    srv = _layered_server(factory, "layer_envflag", script, env={"GALAXY_LAYERED_MIND": "1"}, tmp_path=tmp_path)
    c = srv.client
    cfg = c.get("/api/config")
    assert cfg["layered_mind"] is True
    tid = c.post("/api/threads", {"title": "全局分层"})["thread"]["id"]
    # No explicit layered flag: config turns layered mode on.
    r = c.post("/api/chat", {"text": "去厨房", "thread_id": tid, "provider": "mock"})
    assert r["layered"] is True and r["doing"] == "去厨房"
    assert c.get("/api/environment")["position"]["location"] == "kitchen"
    assert _act(c, reset=True)["ok"] is True
    env = c.get("/api/environment")
    assert env["position"]["location"] == "room" and env["dynamic"]["body"]["ate"] is False
    # After reset, all fixed home anchors are re-materialized.
    assert {"door", "sink", "toothbrush"} <= {p["id"] for p in env["props"]}


def test_legacy_mode_remains_default_and_actions_execute(factory, tmp_path):
    script = [{
        "speech": "我把书拿起来了。",
        "actions": [{"intent": "take", "target": "book"}],
        "memory_writes": [], "outbox": [], "state_updates": [], "citations": [], "internal_notes": "",
    }]
    srv = _layered_server(factory, "layer_legacy", script, tmp_path=tmp_path)
    c = srv.client
    tid = c.post("/api/threads", {"title": "旧模式兼容"})["thread"]["id"]
    r = c.post("/api/chat", {"text": "拿书", "thread_id": tid, "provider": "mock"})
    assert r["layered"] is False
    assert r["speech"] == "我把书拿起来了。"
    assert [(a["intent"], a["target"]) for a in r["actions"]] == [("take", "book")]
    assert r["action_results"][0]["ok"] is True
    assert next(o for o in c.get("/api/world")["objects"] if o["id"] == "book")["location"] == "held"
    # The surroundings section is available in legacy prompts too (additive).
    ctx = c.post("/api/context", {"text": "看看环境"})
    assert "## 周围环境（固定位置 + 动态变化）" in ctx["system"]
    assert "environment" in ctx


def test_layered_roleplay_simulation_does_not_mutate_world(factory, tmp_path):
    script = [
        {"thought": "困了，先睡吧", "doing": "睡觉", "speech": "晚安。"},
        {"thought": "出去走走", "doing": "走在路上", "speech": "出去走走。"},
        {"thought": "给小林发个消息", "doing": "给小林发消息：别等我了", "speech": ""},
    ]
    srv = _layered_server(factory, "layer_roleplay", script, tmp_path=tmp_path)
    c = srv.client
    tid = c.post("/api/threads", {"title": "角色扮演模拟"})["thread"]["id"]
    # Real (non-roleplay) prep so the sleep preconditions are genuinely met.
    for doing in ("换鞋", "洗脸", "刷牙", "去卧室"):
        res = _act(c, doing)
        assert res["ok"] is True and res["blocked"] is False, (doing, res)
    snap_env = c.get("/api/environment")
    snap_world = c.get("/api/world")
    snap_outbox = c.get("/api/outbox", params={"limit": 50})["items"]
    assert snap_env["time"]["now"] == "2026-12-21 22:47"

    # 1) Roleplay sleep: continuity passes and the standby loop "runs" as a
    # simulation, but the real clock/env/sleep/daylog must be unchanged.
    r = c.post("/api/chat", {"text": "我困了，晚安", "thread_id": tid, "provider": "mock",
                             "layered": True, "roleplay": True})
    assert r["layered"] is True and r["roleplay"] is True
    assert r["blocked"] is False and r["doing"] == "睡觉"
    assert r["sleep"]["ran"] is True and r["sleep"]["simulated"] is True
    assert r["sleep"]["quality"] == "morning"  # simulated result is still described
    sleep_actions = [a for a in r["actions"] if a["tool"] == "sleep"]
    assert sleep_actions and sleep_actions[0]["simulated"] is True
    assert all(a.get("simulated") is True for a in r["actions"]), r["actions"]
    assert r["action_results"][-1]["simulated"] is True and r["action_results"][-1]["roleplay"] is True
    assert r["maintenance"]["simulated"] is True
    assert r["environment"]["position"]["location"] == "bedroom"
    assert r["environment"]["time"]["now"] == "2026-12-21 22:47"
    post_env = c.get("/api/environment")
    assert post_env["time"] == snap_env["time"]
    assert post_env["dynamic"]["body"] == snap_env["dynamic"]["body"]
    assert post_env["sleep"] == snap_env["sleep"]
    assert post_env["today"]["summary"] == snap_env["today"]["summary"]
    # No real standby_loop event: only roleplay-flagged audit events exist.
    standby_events = [e for e in _events(c) if e["topic"] == "standby_loop"]
    assert standby_events and all(e["roleplay"] is True for e in standby_events)
    # Timeline must not present roleplay events as executed facts.
    tl = _timeline(c)
    assert all(e["epistemic"] == "roleplay" for e in tl if e.get("topic") == "standby_loop")

    # 2) Roleplay walk: world actions are simulated, street props are NOT
    # registered in the real environment, clock/location stay put.
    r = c.post("/api/chat", {"text": "出去走走吧", "thread_id": tid, "provider": "mock",
                             "layered": True, "roleplay": True})
    assert r["roleplay"] is True and r["doing"] == "走在路上"
    assert [a["tool"] for a in r["actions"]] == ["put_on_shoes", "open_door", "go_out", "walk_road"]
    assert all(a["simulated"] is True for a in r["actions"])
    assert all(x["simulated"] is True for x in r["action_results"])
    assert "走在路上" in r["world_update"]
    post_env = c.get("/api/environment")
    assert post_env["position"] == snap_env["position"]
    assert post_env["time"] == snap_env["time"]
    assert {p["id"] for p in post_env["props"]} == {p["id"] for p in snap_env["props"]}
    assert "road" not in {p["id"] for p in post_env["props"]}
    # Underlying world objects are untouched too.
    post_world = c.get("/api/world")
    assert [(o["id"], o["location"]) for o in post_world["objects"]] == [(o["id"], o["location"]) for o in snap_world["objects"]]

    # 3) Roleplay send_message: no real Outbox item, no message delivered.
    r = c.post("/api/chat", {"text": "给小林发个消息", "thread_id": tid, "provider": "mock",
                             "layered": True, "roleplay": True})
    assert r["doing"] == "给小林发消息：别等我了"
    assert r["outbox"] == []
    assert any(a["tool"] == "send_message" and a["simulated"] is True for a in r["actions"])
    assert "模拟" in r["world_update"]
    outbox = c.get("/api/outbox", params={"limit": 50})["items"]
    assert [(i["id"], i["content"]) for i in outbox] == [(i["id"], i["content"]) for i in snap_outbox]

    # Non-roleplay actions after roleplay still advance time normally.
    r = _act(c, "看手机")
    assert r["ok"] is True and r["environment"]["time"]["now"] == "2026-12-21 22:52"

    # Direct maintenance_act with roleplay=true also simulates without mutation.
    snap = c.get("/api/environment")
    direct = _act(c, "走在路上", roleplay=True)
    assert direct["ok"] is True and direct["blocked"] is False
    assert direct["maintenance"]["simulated"] is True
    assert all(a["simulated"] is True for a in direct["actions"])
    after = c.get("/api/environment")
    assert after["position"] == snap["position"] and after["time"] == snap["time"]
    assert after["dynamic"]["body"] == snap["dynamic"]["body"]
