"""Exercise the same HTTP API as the page, with ephemeral model state only."""

from datetime import date, timedelta

import pytest
import torch
from fastapi.testclient import TestClient

from natlife.n1_lab import MAX_BODY, ROOT, TTL, URL, app


@pytest.fixture(scope="module")
def client():
    for name in ("mixture", "voice", "contrast", "cue"):
        if not (ROOT / "adapters" / f"n1_{name}.pt").is_file():
            pytest.skip(f"local N1 {name} checkpoint unavailable")
    threads = torch.get_num_threads()
    torch.set_num_threads(3)
    try:
        with TestClient(app, base_url=URL) as c:
            yield c
    finally:
        torch.set_num_threads(threads)


def post(client, action, state=None, status=200, **data):
    if state:
        data.update(session=state["session"], version=state["version"])
    res = client.post("/api/action", json=dict(action=action, **data))
    assert res.status_code == status, res.text
    return res.json()


def test_local_only_and_private_errors(client):
    page = client.get("/")
    assert page.status_code == 200 and "日历回忆" in page.text
    assert page.headers["cache-control"] == "no-store"
    for name in ("origin", "host"):
        assert client.get("/", headers={name: "external.invalid"}).status_code == 403
    assert client.post("/api/action", content="{}").status_code == 415
    post(client, "start", status=413, text="x" * MAX_BODY)
    assert "private" not in str(post(client, "start", status=422, unknown="private"))


def test_tabs_versions_expiry_and_validation(client):
    a, b = post(client, "start"), post(client, "start")
    assert a["session"] != b["session"]
    for text in (" ", "字" * 95, "😀" * 30):
        post(client, "record", a, text=text, status=422)
    for days in (0, 366, 1.1, True):
        post(client, "advance", a, days=days, status=422)
    updated = post(client, "record", a, text="今天午饭吃了米粉。")
    assert updated["turn"] == updated["version"] == 1
    post(client, "record", a, text="重复写入。", status=409)
    post(client, "idle", b, status=422)
    app.state.lab.tabs[b["session"]].touched -= TTL
    post(client, "idle", b, status=410)
    new = post(client, "start", updated)
    assert new["turn"] == new["version"] == 0
    post(client, "idle", updated, status=410)
    post(client, "close", new)
    post(client, "idle", new, status=410)


def test_concept_idle_and_calendar(client):
    state = post(client, "start")
    for text in ("照片放在箱子。", "箱子在书房。", "接下来聊照片。"):
        state = post(client, "record", state, text=text)
    answer = post(client, "concept", state, text="它在哪个房间？")
    assert "书房" in answer["text"] and 1 in answer["sources"]
    for out in (answer, post(client, "idle", state)):
        assert out["text"] and sum(out["experts"].values()) == pytest.approx(1)
        assert out["version"] == out["turn"] == 3
        assert set(out) == {
            "session",
            "version",
            "turn",
            "day",
            "text",
            "ended",
            "experts",
            "focus",
            "sources",
        }

    for food in ("米粉", "水饺"):
        state = post(client, "record", state, text=f"今天午饭吃了{food}。")
        answer = post(client, "recall", state, text="今天午饭吃了什么？")
        assert answer["token"] == food and answer["source"] == state["turn"]
    later = post(client, "advance", state, days=1)
    assert date.fromisoformat(later["day"]) == date.fromisoformat(state["day"]) + timedelta(days=1)
    answer = post(client, "recall", later, text="昨天午饭吃了什么？")
    assert (answer["token"], answer["source"], answer["age"]) == ("水饺", 5, 1)
    later = post(client, "advance", later, days=31)
    assert post(client, "recall", later, text="上次午饭吃了什么？")["token"] is None
    post(client, "close", later)
