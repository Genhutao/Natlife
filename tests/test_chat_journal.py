"""Session logs never include arbitrary payloads or change the evidence available to a model."""

import pytest
import torch
from fastapi.testclient import TestClient
from pydantic import ValidationError

from natlife import dialogue_web as web
from natlife.chat_journal import Journal, Recording, signals


def test_allowlisted_and_repeat(tmp_path):
    j = Journal(tmp_path)
    rec = Recording(j, dict(model="a"))
    event = web.Event(action="say", text="能帮我取名字吗")
    row = dict(
        type="step",
        text="名字",
        turn=1,
        signal="other",
        sources=[1],
        profile="private",
        password="private",
    )
    assert rec.accept(event, row) is None
    rec.enabled = True
    assert rec.accept(event, row)["count"] == 1
    rec.accept(web.Event(action="tick"), dict(row, voluntary=True))
    assert len(j.sessions()) == 1
    rows = j.rows(rec.key)
    assert "private" not in str(rows)
    assert [x[2]["action"] for x in rows] == ["say", "tick"]
    assert "连续重复" in list(signals(rows))[1][-1]
    assert j.rows(rec.key, limit=1) == rows[-1:]
    assert j.delete(rec.key) == 1 and j.rows(rec.key) == []
    j.close()


def test_protocol():
    for fields in [
        dict(action="journal"),
        dict(action="discard_log", turn=7),
        dict(action="journal", enabled=True, text="bad"),
    ]:
        with pytest.raises(ValidationError):
            web.Event(**fields)


def test_journal_connection(tmp_path):
    if not (web.ROOT / "adapters/n1_resonance.pt").exists():
        pytest.skip("requires local weights")
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    base = "http://127.0.0.1:18471"
    try:
        with TestClient(
            web.create_app(18471, journal=True, journal_folder=tmp_path), base_url=base
        ) as c:

            def channel():
                return c.websocket_connect("ws://127.0.0.1:18471/session", headers={"origin": base})

            def act(w, a, **kwargs):
                w.send_json(dict(action=a, **kwargs))
                out = w.receive_json()
                return w.receive_json() if out["type"] == "activity" else out

            with channel() as a, channel() as b:
                assert a.receive_json()["journal_available"] and b.receive_json()["journal_available"]
                act(a, "auto", enabled=False)
                act(b, "auto", enabled=False)
                act(a, "journal", enabled=True)
                answer = act(a, "say", text="今天有点低落")
                assert answer["journal"]["count"] == 1
                assert "journal" not in act(b, "say", text="不应写入")
                act(a, "tick")
                act(a, "advance", days=2)
                act(a, "journal", enabled=False)
                act(a, "say", text="停止记录")
                act(a, "reset")
                act(a, "journal", enabled=True)
                act(a, "say", text="即将移除")
                assert act(a, "discard_log")["journal"]["count"] == 0
            j = Journal(tmp_path)
            assert len(j.sessions()) == 1
            rows = j.rows(j.sessions()[0][0])
            assert [r[2]["action"] for r in rows] == ["say", "tick", "advance"]
            assert rows[0][-1]["text"] == answer["text"] and rows[2][2]["days"] == 2
            j.close()
    finally:
        torch.set_num_threads(before)
