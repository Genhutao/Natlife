"""Exercise actual WebSocket action order, tab isolation and idle cancellation."""

from threading import Event as Barrier

import pytest
import torch
from fastapi.testclient import TestClient
from pydantic import ValidationError
from starlette.websockets import WebSocketDisconnect

from natlife import dialogue_web as web

BASE = "http://127.0.0.1:18450"
WS = "ws://127.0.0.1:18450/session"


@pytest.fixture(scope="module")
def network():
    for name in ("resonance", "mind", "speech", "mixture", "voice", "contrast", "cue"):
        if not (web.ROOT / "adapters" / f"n1_{name}.pt").exists():
            pytest.skip("local N1 weights unavailable")
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        yield web.NeuralDialogue.load("n1_resonance")
    finally:
        torch.set_num_threads(threads)


@pytest.fixture
def client(network, monkeypatch):
    monkeypatch.setattr(web.NeuralDialogue, "load", lambda version: network)
    with TestClient(web.create_app(18450, delay=0.18, next_delay=0.25), base_url=BASE) as c:
        yield c


def connect(client, origin=BASE):
    return client.websocket_connect(WS, headers={"origin": origin})


def ask(ws, action, **values):
    ws.send_json(dict(action=action, **values))
    response = ws.receive_json()
    if response["type"] == "activity":
        response = ws.receive_json()
    return response


@pytest.mark.parametrize(
    "payload",
    [
        dict(action="say", text=" "),
        dict(action="say", text="😀" * 24),
        dict(action="advance", days=True),
        dict(action="advance", days=-2),
        dict(action="feedback", turn=1, intent="idle"),
        dict(action="feedback", intent="listen"),
        dict(action="undo", turn=0),
        dict(action="tick", turn=1),
        dict(action="auto"),
        dict(action="reset", enabled=True),
        dict(action="advance", days=3, text="secret"),
    ],
)
def test_validate(payload):
    with pytest.raises(ValidationError):
        web.Event(**payload)


def test_origin_control_and_private_errors(client):
    assert 'id="coach"' in client.get("/").text
    with pytest.raises(WebSocketDisconnect) as denied, connect(client, "https://external.invalid"):
        pytest.fail("unexpected cross-site session")
    assert denied.value.code == 1008
    with connect(client) as ws:
        assert "sad" in ws.receive_json()["options"]
        assert ask(ws, "tick")["type"] == "error"
        r = ask(ws, "say", text="secret" * 22)
        assert r["type"] == "error" and "secret" not in str(r)
        assert ask(ws, "auto", enabled=False)["auto"] is False


def test_correct_undo_isolate_and_reset(client):
    with connect(client) as a, connect(client) as b:
        for ws in (a, b):
            assert ws.receive_json()["type"] == "ready"
            ask(ws, "auto", enabled=False)
        initial = ask(a, "say", text="你好")
        assert initial["turn"] == 1 and initial["adapted"] == 0
        assert ask(a, "feedback", turn=2, intent="anxious")["type"] == "error"
        after = ask(a, "feedback", turn=1, intent="anxious")
        assert after["can_undo"] and after["mood"] == "anxious" and after["adapted"] > 0
        assert ask(b, "say", text="你好") == initial
        assert ask(a, "undo", turn=1)["adapted"] == 0
        assert ask(a, "undo", turn=1)["type"] == "error"
        ask(a, "feedback", turn=1, intent="angry")
        assert ask(a, "say", text="你好")["signal"] == "angry"
        assert ask(a, "undo", turn=1)["type"] == "error"
        assert ask(a, "advance", days=2)["days"] == 2
        assert ask(a, "feedback", turn=2, intent="listen")["type"] == "error"
        assert ask(a, "reset")["type"] == "reset"
        assert ask(a, "say", text="你好") == initial


def test_background_is_speculative(client, monkeypatch):
    started, release = Barrier(), Barrier()
    original = web.infer

    def delayed(c, text, day):
        if text is None:
            started.set()
            if not release.wait(4):
                raise RuntimeError("interruption timed out")
        return original(c, text, day)

    monkeypatch.setattr(web, "infer", delayed)
    event = web.Event.model_validate_json
    read = Barrier()

    def monitor(packet):
        item = event(packet)
        if item.action == "say" and item.text == "先别打扰我":
            read.set()
        return item

    monkeypatch.setattr(web.Event, "model_validate_json", monitor)
    with connect(client) as ws:
        ws.receive_json()
        assert ask(ws, "say", text="我有点失落")["turn"] == 1
        try:
            assert ws.receive_json() == dict(type="activity", idle=True)
            assert started.wait(3)
            ws.send_json(dict(action="say", text="先别打扰我"))
            assert read.wait(3)
        finally:
            release.set()
        assert ws.receive_json() == dict(type="activity", idle=False)
        reply = ws.receive_json()
        assert reply["turn"] == 2 and reply["move"] == "listen" and not reply["tick"]
        assert ask(ws, "tick")["move"] == "wait"
