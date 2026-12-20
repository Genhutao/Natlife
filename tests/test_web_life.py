"""Web memory, routing, isolation, and release evidence. No user data or model weights needed."""

import hashlib
import json
from datetime import date, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from natlife.galaxy_web import Prompt, app
from natlife.life_memory import LifeMemory, day_for, overview
from natlife.web_life import choose

TODAY = date(2027, 1, 1)
ROOT = Path(__file__).resolve().parents[1] / "natlife"


@pytest.fixture
def memory(tmp_path):
    db = LifeMemory(tmp_path)
    yield db
    db.close()


def test_rollover_and_index(tmp_path):
    db = LifeMemory(tmp_path)
    try:
        ids = db.remember("今天我在公园跑步，下午去图书馆还书。", TODAY - timedelta(days=1))
        assert len(ids) == 2
        assert not db.remember("昨天我在公园跑步。", TODAY)
        db.remember("我今天学了摄影。", TODAY)
        assert db.recall("昨天我干嘛了", TODAY).kind == "L2 经历"
        assert db.consolidate() == 3
        assert db.consolidate() == 0
        fitted = db.fit_index(db.examples())
        assert db.publish(fitted)
    finally:
        db.close()
    db = LifeMemory(tmp_path)
    try:
        assert db.index["weights"].numel() == 2304
        recall = db.recall("我昨天大概做了点啥？", TODAY)
        assert recall.kind == "L3 主题" and "摄影" not in recall.text and "还书" in recall.text
        assert set(recall.ids) == set(ids)
        assert "公园" in db.recall("2026年12月31日我干了什么？", TODAY).text
        assert "摄影" in db.recall("今天我做了什么？", TODAY).text
        assert db.forget(ids[0]) and not db.forget(ids[0])
        assert not db.file.exists() and not db.publish(fitted)
        assert "跑步" not in db.recall("昨天我干了什么？", TODAY).text
        assert not any("跑步" in e.gist for e in db.rows("concept"))
        assert db.recall("前天我干了什么？", TODAY).kind == "无记录"
    finally:
        db.close()


def test_restrict_sources(memory):
    for text in [
        "我昨天做了什么？",
        "我明天去上海。",
        "我如果去了学校",
        "我喜欢扮演小麦",
        "昨天他去了海边",
        "我的密码是测试文本",
        "2027-02-30我去了花店。",
        "2027-01-02我去了花店。",
    ]:
        assert not memory.remember(text, TODAY), text
    assert memory.recall("我今天没有散步，而是逛街。我做了什么？", TODAY) is None
    assert memory.recall("我之前想做什么来着？", TODAY) is None
    assert day_for("2026/12/31", TODAY) == TODAY - timedelta(days=1)
    memory.remember("我的名字是小蓝。", TODAY)
    memory.remember("更正，我叫小舟。", TODAY)
    recall = memory.recall("你记得我的名字吗？", TODAY)
    assert "小蓝" not in recall.text and "小舟" in recall.text


def test_focus_preserves_topics_only():
    view = overview(
        "前面我们大概聊了什么？", ["我想学素描", "密码是测试", "去图书馆借书", "请扮演小美", "学钢琴"]
    )
    assert all(t in view.text for t in ["素描", "借书", "钢琴"])
    assert "测试" not in view.text and "小美" not in view.text
    assert overview("你叫什么名字？", []) is None
    assert overview("概括上文", []).ids == []


def test_followup_routing():
    messages = [dict(role="user", content=q) for q in ["我想学画画。", "要是我不知道呢", "？"]]
    assert choose(messages) == "conversation"
    assert choose(messages, True) == "skills"


def test_local_controls_require_page():
    c = TestClient(app, base_url="http://127.0.0.1:18082")
    assert c.get("/life").status_code == 403
    assert (
        c.post(
            "/life",
            headers={"X-Galaxy": "chat", "Origin": "http://example.org"},
            json={"action": "idle"},
        ).status_code
        == 403
    )
    assert c.get("/life", headers={"host": "example.org"}).status_code == 400
    p = Prompt(
        text="继续", history=[dict(user="字" * 1000, assistant="答" * 201)], temperature=0, limit=64
    )
    assert len(p.messages()) == 1


def test_dialogue_evidence():
    def result(name):
        return json.loads((ROOT / "results" / (name + ".json")).read_text(encoding="utf8"))

    data = (ROOT / "data" / "conversation.jsonl").read_bytes()
    training = [json.loads(l)["messages"] for l in data.splitlines()]
    train = result("train_conversation40")
    assert train["data_sha256"] == hashlib.sha256(data).hexdigest() and len(training) == train["rows"]
    new = result("conversation_conversation40")
    assert all(c["messages"] not in training for c in new["cases"])
    for baseline in ("skills36", "galaxy24"):
        old = result("conversation_" + baseline)
        assert [c["messages"] for c in new["cases"]] == [c["messages"] for c in old["cases"]]
        assert new["passed"] > old["passed"]
    gpu = result("gpu_conversation40")
    web = result("web_life")
    assert train["sha256"] == gpu["sha256"] == new["sha256"] == web["sha256"]
    assert len(gpu["cases"]) >= 3 and all(
        c["same_tokens"] and c["max_logit_error"] < 1e-3 for c in gpu["cases"]
    )
    assert web["passed"] and web["active"] and web["index"] > 0 and web["rank"] > 36
    assert len(web["blind"]) >= 8 and sum(c["actual"] == c["expected"] for c in web["blind"]) >= 6


def test_drama_follows_character_and_resets():
    from natlife.scenes import scene_messages, scene_role

    def user(q):
        return dict(role="user", content=q)

    start = user("请扮演一位叫寒音的反派。")
    actor, started = scene_role([start])
    assert actor.name == "寒音" and started
    line = dict(role="assistant", content="我叫寒音。")
    follow = [actor.packet(), start, line, user("为什么？")]
    assert choose(follow) == "scenes"
    assert scene_messages(follow)[-2] == line
    assert scene_role(follow) == (actor, False)
    switch = [*follow[:-1], user("换成南风吧")]
    assert choose(switch) == "roles" and scene_role(switch)[0].name == "南风"
    assert scene_role([*follow[:-1], user("不演了")])[0] is None
    assert choose([user("你觉得故事里有反派吗？")]) != "scenes"


def test_scene_lineage():
    from natlife.scene_practice import rows

    def result(name):
        return json.loads((ROOT / "results" / (name + ".json")).read_text(encoding="utf8"))

    for refined, filename, adapter, parent in [
        (False, "scenes", "scenes40", "roles36"),
        (True, "scenes_refined", "scenes44", "scenes40"),
    ]:
        training = result("train_" + adapter)
        parent_report = result("scene_" + parent)
        evaluation = result("scene_" + adapter)
        assert parent_report["sha256"] == training["parent_sha256"]
        assert training["sha256"] == evaluation["sha256"]
        data = (ROOT / "data" / (filename + ".jsonl")).read_bytes()
        assert [json.loads(line) for line in data.splitlines()] == list(rows(refined))
        assert hashlib.sha256(data).hexdigest() == training["data_sha256"]
        assert all(r["name"] not in data.decode("utf8") for r in evaluation["characters"])
        assert evaluation["identity"] >= parent_report["identity"]

    gpu = result("gpu_scenes44")
    assert gpu["sha256"] == result("train_scenes44")["sha256"]
    assert len(gpu["cases"]) >= 3 and all(
        c["same_tokens"] and c["max_logit_error"] < 1e-3 for c in gpu["cases"]
    )


def test_scene_retry_counts_both_attempts():
    import asyncio

    from natlife.web_life import WebLife

    repeated = "我等你很久了，你终于来了。"
    batch = [
        dict(role="system", content="角色"),
        dict(role="user", content="你好"),
        dict(role="assistant", content=repeated),
        dict(role="user", content="你等了多久？"),
    ]

    class Actor:
        async def local_stream(self, client, messages, prompt):
            yield (repeated if len(messages) > 2 else "足足三年。"), None, None
            yield "", "stop", dict(completion_tokens=5)

    async def test():
        steps = []
        frames = [
            x
            async for x in WebLife.scene_stream(Actor(), None, batch, None, lambda t, s: steps.append(t))
        ]
        assert "".join(x[0] for x in frames) == "足足三年。"
        assert sum(x[2]["completion_tokens"] for x in frames if x[2]) == 10
        assert steps == ["台词复核"]

    asyncio.run(test())
