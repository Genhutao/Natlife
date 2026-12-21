"""L4 memory-gate regression tests (cue-linked, gradual, low/high-power circuit).

These cover the design the user emphasized:
- L3 recovery layer = surface cue association; L4 binding = memories that gradually
  bind as the topic persists and intensifies; the gate opens with persistence /
  intensity / hot cues and closes when the topic shifts.
- High/low power is the overthinking circuit: most turns stay in low-power surface
  talk where memory is only a background influence (not a citation checklist);
  high-power deliberation binds L4 memories.
- The gate is linked to the cue thread (cue heat), persists bindings, and preview
  calls (/api/context, /api/l4-gate persist=false) never mutate the real gate.
- Cooking after taking the fish and putting it into the pot succeeds; a second
  cook while the pot is already cooking fails; a failed put does not mutate pot.
"""

from __future__ import annotations

import json

import pytest

from galaxy_test_servers import GalaxyServer, find_free_port  # noqa: F401


@pytest.fixture(scope="module")
def server():
    s = GalaxyServer(name="l4gate")
    s.start()
    try:
        yield s
    finally:
        s.stop()


def _chat(client, text, thread_id):
    return client.post("/api/chat", json={"text": text, "thread_id": thread_id})


def _cues(gate):
    return [c["cue"] for c in gate["active_cues"]]


def test_gate_gradual_opening_low_high_power_and_topic_shift(server):
    c = server.client
    t = c.post("/api/threads", json={"title": "L4 门控"})
    tid = t["thread"]["id"]
    c.post("/api/memory", json={"kind": "episode", "gist": "用户小时候养过一条鱼",
                                "cues": ["鱼", "小时候"], "thread_id": tid})
    c.post("/api/memory", json={"kind": "episode", "gist": "用户喜欢清淡的鱼",
                                "cues": ["清淡", "鱼"], "thread_id": tid})

    r1 = _chat(c, "今天有点累，随便聊聊", tid)
    g1 = r1["l4_gate"]
    assert g1["circuit"] == "low_power" and g1["l4_count"] == 0
    assert 0.12 <= g1["openness"] < 0.45, g1
    assert g1["gate_size"] <= 2

    r2 = _chat(c, "还是刚才那件事，我有点难过", tid)
    g2 = r2["l4_gate"]
    assert g2["circuit"] == "low_power", "low-power surface talk stays the default"
    assert g2["persistence"] > g1["persistence"]
    assert g2["openness"] > g1["openness"], "gate opens gradually with persistence"
    assert g2["l4_count"] == 0, "L4 binding stays closed in low-power mode"
    assert g2["active_cues"], "cue heat must be tracked"

    r3 = _chat(c, "我真的记得小时候那条鱼，很重要", tid)
    g3 = r3["l4_gate"]
    assert g3["circuit"] == "high_power", "explicit recall + intensity + persistence opens high-power circuit"
    assert g3["openness"] > g2["openness"]
    assert g3["gate_size"] > g2["gate_size"]
    assert g3["l4_count"] >= 1, "high power binds at least one L4 memory"
    assert g3["bound_total"] >= 1
    # L4-bound memory appears in the prompt as L4, not only L3.
    ctx3 = c.post("/api/context", json={"thread_id": tid, "text": "继续说说那条鱼"})
    assert "L4 绑定层" in ctx3["system"]
    assert "记忆入口（L4 门控" in ctx3["system"]
    assert "低功耗" in ctx3["system"] and "高功耗" in ctx3["system"]
    assert "不是每句必用" in ctx3["system"] or "不是每句必须引用" in ctx3["system"]
    assert ctx3["l4_gate"]["circuit"] in ("low_power", "high_power")
    names = [s["name"] for s in ctx3["sections"]]
    assert "self_core" in names and "memory" in names and "l4" in names

    r4 = _chat(c, "继续说说那条鱼", tid)
    g4 = r4["l4_gate"]
    assert g4["circuit"] == "high_power"
    assert g4["persistence"] > g3["persistence"], "continuation keeps raising persistence"
    assert g4["l4_count"] >= 1
    assert any(cand["kind"] == "memory_binding" for cand in r4["local_worker"]["l4"]["candidates"]), \
        "high-power L4 brief surfaces memory_binding candidates"

    r5 = _chat(c, "今天天气怎么样", tid)
    g5 = r5["l4_gate"]
    assert g5["circuit"] == "low_power", "topic shift closes the high-power circuit"
    assert g5["openness"] < g4["openness"]
    assert g5["persistence"] < g4["persistence"]
    assert g5["l4_count"] == 0
    assert g5["topic_shift"] is True

    # Active cues are readable phrases from the user's text, not stop-char n-gram noise.
    assert "今天有点累" in _cues(g1)
    assert "今天点累" not in _cues(g1)
    assert "我有点难过" in _cues(g2)
    assert "条鱼" in _cues(g4)

    # Cue heat links to the gate: repeated cue gets hotter, topic-shift cues cool down.
    hot4 = {x["cue"]: x["heat"] for x in g4["active_cues"]}
    assert hot4.get("条鱼", 0) > 0.5
    assert g5["active_cues"], "hot cues remain visible after shift (decayed)"
    assert max(x["heat"] for x in g5["active_cues"]) <= max(x["heat"] for x in g4["active_cues"])


def test_gate_bindings_self_core_and_low_power_background(server):
    c = server.client
    t = c.post("/api/threads", json={"title": "L4 绑定与背景影响"})
    tid = t["thread"]["id"]
    c.post("/api/memory", json={"kind": "episode", "gist": "用户小时候养过一条鱼",
                                "cues": ["鱼", "小时候"], "thread_id": tid})
    c.post("/api/memory", json={"kind": "episode", "gist": "用户喜欢清淡的鱼",
                                "cues": ["清淡", "鱼"], "thread_id": tid})

    low = _chat(c, "今天有点累，随便聊聊", tid)
    assert low["l4_gate"]["circuit"] == "low_power"
    assert low["citations"] == [], "low-power surface talk must not force memory citations"
    assert not any(x["kind"] == "memory_binding" for x in low["local_worker"]["l4"]["candidates"])

    # A memory matching a surface cue can be an L3 background influence in low power.
    # (Avoid explicit recall words like "想起" here: those legitimately open the high-power circuit.)
    low2 = _chat(c, "我有点难过，想吃清淡的鱼", tid)
    g2 = low2["l4_gate"]
    assert g2["circuit"] == "low_power"
    assert g2["l3_count"] >= 1 and g2["l4_count"] == 0
    l4c = low2["local_worker"]["l4"]["candidates"]
    assert any(x["kind"] in ("subconscious", "memory") for x in l4c), \
        f"low-power memory should surface only as a background/subconscious hint: {l4c}"

    high = _chat(c, "我真的记得小时候那条清淡的鱼，很重要，一直记得", tid)
    g = high["l4_gate"]
    assert g["circuit"] == "high_power"
    assert g["l4_count"] >= 1

    st = c.get("/api/l4-gate", params={"thread_id": tid})
    assert st["state"]["circuit"] == "high_power"
    assert st["bindings"], "bindings should be persisted for the thread"
    b = st["bindings"][0]
    assert b["memory_id"].startswith("mem_") and b["strength"] > 0.3 and b["hits"] >= 1
    assert isinstance(b["gist"], str) and b["gist"]

    # Self-core and state expose the gate + bindings (read-only projection).
    sc = c.get("/api/self-core")
    assert "l4_gate" in sc and sc["l4_gate"]["state"]["circuit"] in ("low_power", "high_power")
    assert "memory_gate" in sc["core"]["jue"]
    state = c.get("/api/state")
    assert state["self_core"]["l4_gate"]["state"]["thread_id"] == tid
    assert "l4_gate" in c.get("/api/pulse") or "modules" in c.get("/api/pulse")

    # Prompt memory section separates L3 recovery and L4 binding and says memory is optional.
    ctx = c.post("/api/context", json={"thread_id": tid, "text": "继续说说那条鱼"})
    sys = ctx["system"]
    assert ("L3 恢复层" in sys) or ("L4 绑定层" in sys), "prompt must label memory layers"
    assert "L4 绑定层" in sys, "high-power preview should expose bound L4 memories"
    assert "低功耗" in sys and "高功耗" in sys
    assert "引用规则" in sys and "不依赖就不填" in sys
    assert ctx["memory_search"]["gate"]["thread_id"] == tid
    # Context preview must not mutate gate state.
    before = c.get("/api/l4-gate", params={"thread_id": tid})["state"]["openness"]
    c.post("/api/context", json={"thread_id": tid, "text": "继续说说那条鱼"})
    after = c.get("/api/l4-gate", params={"thread_id": tid})["state"]["openness"]
    assert abs(before - after) < 1e-9, "context preview must not mutate the real gate"


def test_l4_gate_endpoint_preview_and_reset(server):
    c = server.client
    t = c.post("/api/threads", json={"title": "L4 接口"})
    tid = t["thread"]["id"]
    c.post("/api/memory", json={"kind": "episode", "gist": "用户喜欢清淡的鱼",
                                "cues": ["清淡", "鱼"], "thread_id": tid})

    p1 = c.post("/api/l4-gate", json={"thread_id": tid, "text": "今天有点累", "persist": True})
    assert p1["ok"] is True and p1["preview"] is False
    open1 = p1["state"]["openness"]
    p2 = c.post("/api/l4-gate", json={"thread_id": tid, "text": "还是刚才那件事，我有点难过", "persist": False})
    assert p2["preview"] is True
    assert c.get("/api/l4-gate", params={"thread_id": tid})["state"]["openness"] == open1, \
        "persist=false preview must not write gate state"
    p3 = c.post("/api/l4-gate", json={"thread_id": tid, "text": "还是刚才那件事，我有点难过", "persist": True})
    assert p3["state"]["persistence"] > p1["state"]["persistence"]
    assert p3["state"]["openness"] > open1
    assert p3["memory_search"]["gate"]["openness"] == p3["state"]["openness"]
    # Low-power preview: L4 closed; L3 at most gate_size.
    assert p3["state"]["l4_count"] == 0
    assert len(p3["memory_search"]["items"]) <= p3["state"]["gate_size"]

    d = c.delete("/api/l4-gate", params={"thread_id": tid})
    assert d["ok"] is True and d["reset"] is True
    after = c.get("/api/l4-gate", params={"thread_id": tid})
    assert after["state"] is None and after["bindings"] == []
    # Unknown thread: evaluate works from scratch; missing thread_id -> 400.
    bad = c.post("/api/l4-gate", json={"text": "hi"}, expect=400)
    assert bad["ok"] is False


def test_tacit_interaction_attaches_imagery_feelings_associations(server):
    """L4 "默契交互": subconscious attaches imagery/feelings/associations instead of
    explicit motives for L3 to filter; the text flow can naturally catch one
    ("我想到了终末地")."""
    c = server.client
    t = c.post("/api/threads", json={"title": "默契交互"})
    tid = t["thread"]["id"]
    c.post("/api/memory", json={
        "kind": "episode", "gist": "用户今天一直在玩《终末地》，有点停不下来",
        "cues": ["终末地", "游戏", "停不下来"], "thread_id": tid,
    })
    ctx = c.post("/api/context", json={"text": "今天一直在玩一个游戏，有点停不下来", "thread_id": tid})
    l4 = ctx["l4"]
    tacit = l4["tacit"]
    assert tacit["mode"] == "low_power"
    assoc = [a["text"] for a in tacit["associations"]]
    assert "终末地" in assoc, f"tacit should surface the 《终末地》 title, got {assoc}"
    assert any("终末地" in x for x in tacit["imagery"])
    assert tacit["feelings"], "tacit feelings should be present"
    assert "不是动机" in tacit["note"] and "自然接住" in tacit["note"]
    # No directive/motive wording in the tacit layer or memory hints.
    blob = json.dumps(tacit, ensure_ascii=False)
    for bad in ("应该", "必须", "去聊", "请说", "你需要"):
        assert bad not in blob, f"tacit must not be a motive command; found {bad!r} in {blob}"
    for cand in l4["candidates"]:
        if cand["kind"] in ("memory_binding", "subconscious"):
            assert "贴片" in cand["text"] and "应该" not in cand["text"]

    sys = ctx["system"]
    assert "L4 潜意识贴片" in sys and "默契交互" in sys
    assert "终末地" in sys
    assert "我想到了终末地" in sys, "prompt should illustrate natural catching, not motive filtering"
    assert "不是“必须去做/必须说”的动机" in sys
    # Transparency: no proactive mechanism dump, but when asked the model may
    # honestly explain the association / influence; never instruct concealment.
    assert "不必主动讲解内部 L4 机制" in sys
    assert "可如实说明" in sys and "不要编造未发生的经历" in sys
    assert "不要解释" not in sys
    assert "默契交互" in ctx["system"] and "潜意识贴片" in sys

    # A high-power continuation makes the tacit layer high_power (clearer贴片).
    r1 = c.post("/api/chat", json={"text": "今天一直在玩一个游戏，有点停不下来", "thread_id": tid})
    assert r1["local_worker"]["l4"]["tacit"]["associations"], "chat response should expose the tacit layer"
    assert any("终末地" in a["text"] for a in r1["local_worker"]["l4"]["tacit"]["associations"])
    sc = c.get("/api/self-core")
    assert "tacit" in sc["core"]["jue"] and sc["core"]["jue"]["tacit"]["associations"]
    c.post("/api/chat", json={"text": "我真的记得《终末地》，一直在玩，很重要", "thread_id": tid})
    ctx2 = c.post("/api/context", json={"text": "继续说说终末地", "thread_id": tid})
    assert ctx2["l4_gate"]["circuit"] == "high_power"
    assert ctx2["l4"]["tacit"]["mode"] == "high_power"
    assert "终末地" in [a["text"] for a in ctx2["l4"]["tacit"]["associations"]]
    assert "默契贴片" in ctx2["system"] and "高功耗" in ctx2["system"]


def test_cook_after_put_and_failed_put_do_not_mutate(server):
    c = server.client
    # take fish from fridge -> held
    r = c.post("/api/world/act", json={"intent": "take", "target": "fridge_fish_01"})
    assert r["ok"] is True and r["effects"]["location"] == "held"
    # failed put (book not held) must not mutate pot inventory
    bad = c.post("/api/world/act", json={"intent": "put", "target": "book", "params": {"container": "pot"}})
    assert bad["ok"] is False
    w = c.get("/api/world")
    conts = {x["id"]: x for x in w["containers"]}
    assert conts["pot"]["inventory"] == []
    # put fish into pot (raw), then cook succeeds
    put = c.post("/api/world/act", json={"intent": "put", "target": "fridge_fish_01", "params": {"container": "pot"}})
    assert put["ok"] is True, put
    w = c.get("/api/world")
    conts = {x["id"]: x for x in w["containers"]}
    assert conts["pot"]["inventory"] == ["fridge_fish_01"]
    cook = c.post("/api/world/act", json={"intent": "cook", "target": "pot"})
    assert cook["ok"] is True, cook
    assert cook["effects"].get("from_pot") is True
    assert cook["observation"]
    w = c.get("/api/world")
    objs = {x["id"]: x for x in w["objects"]}
    assert objs["pot"]["state"]["cooking"] is True
    assert objs["fridge_fish_01"]["location"] == "pot"
    # second cook fails while already cooking
    again = c.post("/api/world/act", json={"intent": "cook", "target": "pot"})
    assert again["ok"] is False and "cooking" in again["error"].lower()
    # failed cook recorded in ledger and self-state; world unchanged
    assert c.get("/api/actions/self-state")["failed"], "failed cook must be in self-state"
    # "put back on the desk" is a surface placement, not a container: put -> move.
    assert c.post("/api/world/act", json={"intent": "take", "target": "book"})["ok"] is True
    placed = c.post("/api/world/act", json={"intent": "put", "target": "book", "params": {"container": "desk"}})
    assert placed["ok"] is True, placed
    assert placed["effects"]["location"] == "desk"
    assert placed["effects"].get("from_put") is True
    w = c.get("/api/world")
    objs = {x["id"]: x for x in w["objects"]}
    assert objs["book"]["location"] == "desk"
