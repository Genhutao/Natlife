"""Per-detail regression for the layered world: planner branches, continuity,
reset/validation, timezone/time edges, weather parsing/stale fallback, prompt
parser aliases, events/timeline epistemics and surroundings recent-changes.

Each test targets details that are easy to break when editing the keyword
planner, maintenance tools, envtime weather parsing or the layered chat glue.
Complements test_layered_mind.py (end-to-end layered flows) and
test_time_weather_standby.py (clock/weather/standby loops).
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from galaxy_test_servers import ServerFactory, find_free_port, write_mock_script


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _env(**overrides):
    base = {
        "GALAXY_CLOCK_START": "2026-12-21 22:30",
        "GALAXY_WEATHER_ENABLED": "0",
        "GALAXY_STANDBY_SEED": "7",
        "GALAXY_STANDBY_THUNDER_PROB": "0",
        "GALAXY_STANDBY_MESSAGE_PROB": "0",
        "GALAXY_STANDBY_INSOMNIA_PROB": "0",
    }
    base.update(overrides)
    return base


def _act(c, doing=None, **kw):
    body = dict(kw)
    if doing is not None:
        body["doing"] = doing
    return c.post("/api/maintenance/act", body)


def _tools(r):
    return [a.get("tool") or a.get("intent") for a in r.get("actions", [])]


def _world_obj(c, oid):
    return next(o for o in c.get("/api/world")["objects"] if o["id"] == oid)


def _events(c, thread_id="", **params):
    p = {"limit": 200, **params}
    if thread_id:
        p["thread_id"] = thread_id
    return c.get("/api/events", params=p)["events"]


def _timeline(c, thread_id=""):
    p = {"limit": 200}
    if thread_id:
        p["thread_id"] = thread_id
    return c.get("/api/timeline", params=p)["items"]


def _prep(c, steps=("换鞋", "洗脸", "刷牙", "去卧室")):
    for d in steps:
        r = _act(c, d)
        assert r["ok"] is True and r["blocked"] is False, (d, r)


@pytest.fixture(scope="module")
def factory():
    f = ServerFactory()
    try:
        yield f
    finally:
        f.close()


class WeatherMock:
    """Local Open-Meteo-compatible mock with configurable JSON/status."""

    def __init__(self, payload=None, status=200, raw=None):
        self.payload = payload
        self.status = status
        self.raw = raw
        self.requests: list[str] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                outer.requests.append(self.path)
                if outer.raw is not None:
                    body = outer.raw
                elif outer.status == 200:
                    body = json.dumps(outer.payload, ensure_ascii=False).encode("utf-8")
                else:
                    body = b'{"error":"weather down"}'
                self.send_response(outer.status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args):
                pass

        self.port = find_free_port()
        self.url = f"http://127.0.0.1:{self.port}/v1/forecast"
        self.httpd = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        try:
            self.httpd.shutdown()
            self.httpd.server_close()
        except Exception:
            pass


def _cur(**kw):
    d = {
        "time": "2026-12-21T22:00", "temperature_2m": 10.0, "apparent_temperature": 8.0,
        "relative_humidity_2m": 50, "precipitation": 0.0, "weather_code": 0, "wind_speed_10m": 5.0,
    }
    d.update(kw)
    return d


def _weather_env(mock, city="测试城", **overrides):
    return _env(
        GALAXY_WEATHER_ENABLED="1",
        GALAXY_WEATHER_URL=mock.url,
        GALAXY_WEATHER_CITY=city,
        GALAXY_WEATHER_TIMEOUT="2",
        GALAXY_WEATHER_TTL_SEC="1800",
        **overrides,
    )


@pytest.fixture
def weather_mocks():
    mocks: list[WeatherMock] = []

    def make(payload=None, status=200, raw=None):
        m = WeatherMock(payload=payload, status=status, raw=raw)
        mocks.append(m)
        return m

    try:
        yield make
    finally:
        for m in mocks:
            m.close()


# ---------------------------------------------------------------------------
# 1. Planner branches: cook/food, book, fish containers, clean
# ---------------------------------------------------------------------------

def test_planner_cook_eat_clean_and_fish_transfers(factory):
    srv = factory(name="plan_food", env=_env())
    c = srv.client

    # 做饭 → kitchen + cook (fish fridge → pot, pot cooking)
    r = _act(c, "做饭")
    assert r["ok"] is True and r["blocked"] is False and r["unhandled"] is False
    assert _tools(r) == ["move_to", "cook"]
    assert r["environment"]["position"]["location"] == "kitchen"
    assert r["environment"]["time"]["now"] == "2026-12-21 22:47"  # move 2 + cook 15
    assert "锅里炖上了鱼" in r["world_update"]
    world = c.get("/api/world")
    fish = next(o for o in world["objects"] if o["id"] == "fridge_fish_01")
    pot_o = next(o for o in world["objects"] if o["id"] == "pot")
    assert fish["location"] == "pot" and pot_o["state"]["cooking"] is True
    assert pot_o["state"]["contents"] == ["fish"]
    # Cook straight from the fridge does not move the fish into the pot container
    # inventory (that only happens via put-then-cook); fridge inventory loses fish.
    assert next(x for x in world["containers"] if x["id"] == "pot")["inventory"] == []
    assert next(x for x in world["containers"] if x["id"] == "fridge")["inventory"] == []

    # 吃个饭 → clean (already-cooked pot) + eat; ate=true, pot cleaned; +28 min
    r = _act(c, "吃个饭")
    assert r["ok"] is True and _tools(r) == ["clean", "eat"]
    assert "把锅里的鱼吃了" in r["world_update"] and "餐桌、碗筷都摆好了" in r["world_update"]
    # Clock advance uses the planned tool's duration (eat 20 min); the inner
    # clean world action does not add a second duration.
    assert r["environment"]["time"]["now"] == "2026-12-21 23:07"
    assert r["environment"]["dynamic"]["body"]["ate"] is True
    world = c.get("/api/world")
    pot_o = next(o for o in world["objects"] if o["id"] == "pot")
    assert pot_o["state"]["cooking"] is False and pot_o["state"]["clean"] is True
    assert next(x for x in world["containers"] if x["id"] == "pot")["inventory"] == []

    # 洗碗 / 打扫 → kitchen + clean
    for doing in ("洗碗", "打扫"):
        r = _act(c, doing)
        assert r["ok"] is True and _tools(r) == ["move_to", "clean"], (doing, r)
        assert r["environment"]["position"]["location"] == "kitchen"
        assert "收拾干净" in r["world_update"]

    # reset; 拿鱼 → held; 把鱼放进锅 → pot; world observation is localized (锅 not pot)
    assert _act(c, reset=True)["ok"] is True
    r = _act(c, "拿鱼")
    assert _tools(r) == ["take_item"] and _world_obj(c, "fridge_fish_01")["location"] == "held"
    r = _act(c, "把鱼放进锅")
    assert r["ok"] is True and _tools(r) == ["put_item"]
    assert r["world_update"] == "把鱼放进了锅。"
    assert next(x for x in c.get("/api/world")["containers"] if x["id"] == "pot")["inventory"] == ["fridge_fish_01"]

    # reset; 拿鱼 → 把鱼放回冰箱 → back in fridge; localized 冰箱
    assert _act(c, reset=True)["ok"] is True
    assert _act(c, "拿鱼")["ok"] is True
    r = _act(c, "把鱼放回冰箱")
    assert r["ok"] is True and _tools(r) == ["put_item"]
    assert r["world_update"] == "把鱼放进了冰箱。"
    assert _world_obj(c, "fridge_fish_01")["location"] == "fridge"
    assert next(x for x in c.get("/api/world")["containers"] if x["id"] == "fridge")["inventory"] == ["fridge_fish_01"]

    # reset; 拿起书 / 放下书（surface→desk）; 看书; 去书桌
    assert _act(c, reset=True)["ok"] is True
    r = _act(c, "拿起书")
    assert _tools(r) == ["take_item"] and _world_obj(c, "book")["location"] == "held"
    r = _act(c, "放下书")
    assert r["ok"] is True and _tools(r) == ["put_item"]
    assert r["world_update"] == "把书放到了书桌。"
    assert _world_obj(c, "book")["location"] == "desk"
    r = _act(c, "看书")
    assert r["ok"] is True and _tools(r) == ["move_to", "read"]
    assert r["environment"]["position"]["location"] == "desk" and "翻开书读了一会儿" in r["world_update"]
    r = _act(c, "去书桌")
    assert r["ok"] is True and _tools(r) == ["move_to"] and r["environment"]["position"]["location"] == "desk"


# ---------------------------------------------------------------------------
# 2. Planner branches: doors / shoes / out / walk / home / home moves
# ---------------------------------------------------------------------------

def test_planner_door_out_walk_home_and_home_moves(factory):
    srv = factory(name="plan_travel", env=_env())
    c = srv.client

    r = _act(c, "开门")
    assert _tools(r) == ["move_to", "open_door"] and r["environment"]["dynamic"]["body"]["door_open"] is True
    assert r["environment"]["position"]["location"] == "door"
    r = _act(c, "关门")
    assert _tools(r) == ["move_to", "close_door"] and r["environment"]["dynamic"]["body"]["door_open"] is False
    r = _act(c, "穿鞋")
    assert _tools(r) == ["move_to", "put_on_shoes"] and r["environment"]["dynamic"]["body"]["shoes_on"] is True

    # 出门 from door (shoes already on): put_on_shoes idempotent + open_door + go_out
    r = _act(c, "出门")
    assert _tools(r) == ["put_on_shoes", "open_door", "go_out"]
    assert r["environment"]["position"] == {"scene": "street", "scene_name": "街道", "location": "sidewalk", "place": "人行道"}
    assert r["environment"]["dynamic"]["body"]["door_open"] is True
    props = {p["id"] for p in r["environment"]["props"]}
    assert {"road", "sidewalk", "utility_pole_1", "utility_pole_2", "streetlight_1", "crosswalk", "curb"} <= props
    # already street: 出门 → noop; 散步 → walk_road
    r = _act(c, "出门")
    assert r["ok"] is True and r["unhandled"] is False and r["world_update"] == "你已经在街边了。"
    r = _act(c, "散步")
    assert r["ok"] is True and _tools(r) == ["walk_road"] and r["environment"]["position"]["location"] == "road"

    # 回家 → door + close + shoes off
    r = _act(c, "回家")
    assert _tools(r) == ["go_home", "close_door", "take_off_shoes"]
    assert r["environment"]["position"]["location"] == "door"
    assert r["environment"]["dynamic"]["body"]["shoes_on"] is False and r["environment"]["dynamic"]["body"]["door_open"] is False
    # already home: 回家 → noop
    r = _act(c, "回家")
    assert r["ok"] is True and r["world_update"] == "你已经在家了。"

    # 去厨房 / 去洗手间 / 去卧室 / 去门口 / 去书桌
    for doing, loc in (("去厨房", "kitchen"), ("去洗手间", "bathroom"), ("去卧室", "bedroom"),
                       ("去门口", "door"), ("去书桌", "desk")):
        r = _act(c, doing)
        assert r["ok"] is True and _tools(r) == ["move_to"], (doing, r)
        assert r["environment"]["position"]["location"] == loc
    # 出门 from inside the home (desk): put_on_shoes + open_door + go_out.
    r = _act(c, "出门")
    assert _tools(r) == ["put_on_shoes", "open_door", "go_out"]
    assert r["environment"]["position"]["scene"] == "street" and r["environment"]["position"]["location"] == "sidewalk"
    # Already on the street: 走在路上 → walk_road only.
    r = _act(c, "走在路上")
    assert _tools(r) == ["walk_road"] and r["environment"]["position"]["location"] == "road"
    # 走路 from home (reset): shoes + door + out + walk in one immediate step.
    assert _act(c, reset=True)["ok"] is True
    r = _act(c, "走在路上")
    assert _tools(r) == ["put_on_shoes", "open_door", "go_out", "walk_road"]
    assert r["environment"]["position"]["scene"] == "street" and r["environment"]["position"]["location"] == "road"

    # reset clears layered env only (street props no longer active), home anchors return.
    assert _act(c, reset=True)["ok"] is True
    env = c.get("/api/environment")
    assert env["position"]["scene"] == "home" and env["position"]["location"] == "room"
    assert {p["id"] for p in env["props"]} == {
        "door", "shoe_rack", "shoes", "sink", "mirror", "toothbrush", "towel",
        "dining_table", "bowl", "chopsticks",
    }
    assert env["time"]["now"] == "2026-12-21 22:30" and env["time"]["day"] == 1


# ---------------------------------------------------------------------------
# 3. Sleep continuity variants + in_bed coherence
# ---------------------------------------------------------------------------

def test_sleep_continuity_missing_steps_and_in_bed_coherence(factory):
    srv = factory(name="plan_sleep_cont", env=_env())
    c = srv.client

    # door open + shoes on + unwashed at door → 关门 + 换鞋 + 洗脸刷牙 + 走进卧室
    for d in ("穿鞋", "去门口", "开门"):
        assert _act(c, d)["ok"] is True
    r = _act(c, "睡觉")
    assert r["ok"] is False and r["blocked"] is True and r["actions"] == []
    assert r["missing"] == ["关门", "换鞋", "洗脸", "刷牙", "走到卧室床边"]
    desc = r["scene_description"]
    assert "还没关门、换鞋、洗脸刷牙、走进卧室" in desc
    assert "不能直接躺下睡觉" in desc

    # Door open only, at bedroom after wash: blocked with 关门 (description mentions it).
    assert _act(c, reset=True)["ok"] is True
    for d in ("换鞋", "洗脸", "刷牙", "开门", "去卧室"):
        assert _act(c, d)["ok"] is True
    assert c.get("/api/environment")["dynamic"]["body"]["door_open"] is True
    r = _act(c, "睡觉")
    assert r["blocked"] is True and r["missing"] == ["关门"]
    assert "还没关门" in r["scene_description"]
    # blocked changes nothing / no time (换鞋3 + 洗脸7 + 刷牙5 + 开门3 + 去卧室2 = 20min)
    assert r["environment"]["time"]["now"] == "2026-12-21 22:50"

    # 休息 (in bed, not asleep) then 睡觉: face/teeth missing → 洗脸刷牙 only.
    assert _act(c, reset=True)["ok"] is True
    r = _act(c, "休息")
    assert _tools(r) == ["move_to", "rest"] and r["environment"]["dynamic"]["body"]["in_bed"] is True
    r = _act(c, "睡觉")
    assert r["blocked"] is True and r["missing"] == ["洗脸", "刷牙"]
    assert "还没洗脸刷牙" in r["scene_description"] and "现在还站在卧室" in r["scene_description"]
    # in_bed coherence: 吃/散步/出门 are blocked while in bed; leaving the bedroom clears in_bed.
    r = _act(c, "吃个饭")
    assert r["blocked"] is True and r["missing"] == ["下床"] and "还在床上" in r["scene_description"]
    r = _act(c, "散步")
    assert r["blocked"] is True and r["missing"] == ["下床", "换鞋", "出门"] and "还在床上" in r["scene_description"]
    r = _act(c, "出门")
    assert r["blocked"] is True and "还在床上" in r["scene_description"]
    # 看手机 while in bed is allowed and keeps in_bed; 起床 clears it.
    r = _act(c, "看手机")
    assert r["ok"] is True and r["environment"]["position"]["location"] == "bedroom"
    assert r["environment"]["dynamic"]["body"]["in_bed"] is True
    r = _act(c, "起床")
    assert r["ok"] is True and r["environment"]["dynamic"]["body"]["in_bed"] is False
    r = _act(c, "起床")
    assert r["ok"] is True and r["world_update"] == "你已经不在床上了。"
    # Any move_to (even to the room you are in) means getting out of bed.
    assert _act(c, "休息")["ok"] is True
    assert c.get("/api/environment")["dynamic"]["body"]["in_bed"] is True
    r = _act(c, "去卧室")
    assert r["ok"] is True and r["environment"]["dynamic"]["body"]["in_bed"] is False

    # Street → blocked with 回家 etc.
    assert _act(c, reset=True)["ok"] is True
    for d in ("穿鞋", "开门", "出门"):
        assert _act(c, d)["ok"] is True
    r = _act(c, "睡觉")
    assert r["blocked"] is True and r["missing"] == ["回家", "换鞋", "洗脸", "刷牙", "走到卧室床边"]
    assert "还在街上" in r["scene_description"]

    # Phone in hand before sleep → auto put_phone (+1 min) then sleep.
    assert _act(c, reset=True)["ok"] is True
    _prep(c)
    r = _act(c, "看手机")
    assert r["ok"] is True and r["environment"]["dynamic"]["body"]["holding"] == "phone"
    assert r["environment"]["time"]["now"] == "2026-12-21 22:52"  # prep 17 + look 5
    r = _act(c, "睡觉")
    assert r["ok"] is True and _tools(r) == ["put_phone", "sleep"]
    s = r["sleep"]
    assert s["from"] == "2026-12-21 22:53" and s["sleep_minutes"] == 487  # 22:53 → 07:00
    assert s["quality"] == "morning" and s["woke_early"] is False
    assert "把手机放回了书桌" in r["world_update"]
    env = c.get("/api/environment")
    assert env["dynamic"]["body"]["holding"] is None and env["phone"]["held"] is False
    assert env["time"]["now"] == "2026-12-22 07:00" and env["time"]["day"] == 2
    assert env["dynamic"]["body"]["in_bed"] is False and env["dynamic"]["body"]["awake_reason"] == "morning"


# ---------------------------------------------------------------------------
# 4. send_message routing: user vs external reply vs generic outbox
# ---------------------------------------------------------------------------

def test_send_message_user_reply_external_reply_and_generic_outbox(factory):
    srv = factory(name="plan_send", env=_env())
    c = srv.client
    q = c.post("/api/ingress/qq", {"text": "在吗？", "user_id": "u_send", "sender": "小林"})
    assert q["queued"] is True

    r = _act(c, "看手机")
    assert _tools(r) == ["take_phone", "phone_look", "use_phone"]
    assert "聊天（qq·小林，1 条待处理）" in r["world_update"]

    # Phone held + delivered message waiting: "回复用户：好的" still targets the
    # user (web→user) rather than replying to the external message.
    r = _act(c, "回复用户：好的")
    assert r["ok"] is True and _tools(r) == ["send_message"]
    assert "Outbox（web→user）" in r["world_update"]
    items = c.get("/api/outbox", params={"limit": 20})["items"]
    assert [(i["target"].get("channel"), i["target"].get("to"), i["content"]) for i in items] == [("web", "user", "好的")]
    assert c.get("/api/phone")["unanswered"] == 1  # external message still unanswered

    # "回复小林：马上到" → phone_reply → Outbox qq→u_send; screen refreshes.
    r = _act(c, "回复小林：马上到")
    assert r["ok"] is True and _tools(r) == ["send_message"]
    assert "在手机上回复 qq 小林" in r["world_update"]
    items = c.get("/api/outbox", params={"limit": 20})["items"]
    assert any(i["target"].get("channel") == "qq" and i["target"].get("to") == "u_send" and i["content"] == "马上到" for i in items)
    assert c.get("/api/phone")["unanswered"] == 0
    assert "0 条待处理" in c.get("/api/environment")["dynamic"]["phone"]["screen_text"]

    # "给小林发消息：晚点到" (no reply verb) → generic Outbox (channel web, to 小林).
    r = _act(c, "给小林发消息：晚点到")
    assert r["ok"] is True and _tools(r) == ["send_message"]
    assert "Outbox（web→小林）" in r["world_update"]
    items = c.get("/api/outbox", params={"limit": 20})["items"]
    assert any(i["target"].get("channel") == "web" and i["target"].get("to") == "小林" and i["content"] == "晚点到" for i in items)

    # Phone not held: "回他：好" falls back to generic web→user outbox (not phone_reply).
    assert _act(c, "放下手机")["ok"] is True
    r = _act(c, "回他：好")
    assert r["ok"] is True and _tools(r) == ["send_message"]
    assert "Outbox（web→user）" in r["world_update"]
    items = c.get("/api/outbox", params={"limit": 20})["items"]
    assert any(i["target"].get("channel") == "web" and i["target"].get("to") == "user" and i["content"] == "好" for i in items)

    # 放下手机 when already on desk → idempotent "already_put" observation.
    r = _act(c, "放下手机")
    assert r["ok"] is True and r["world_update"] == "手机本来就不在手上。"


# ---------------------------------------------------------------------------
# 5. Noop phrases, lying in bed, register_prop idempotency, repeat phone
# ---------------------------------------------------------------------------

def test_noop_lie_in_bed_register_prop_and_repeat_actions(factory):
    srv = factory(name="plan_noop", env=_env())
    c = srv.client

    # 躺在床上 when not in bed → move to bedroom + rest (sets in_bed); repeat → noop.
    r = _act(c, "躺在床上")
    assert r["ok"] is True and _tools(r) == ["move_to", "rest"]
    assert r["environment"]["dynamic"]["body"]["in_bed"] is True
    r = _act(c, "继续躺在床上")
    assert r["ok"] is True and _tools(r) == ["noop"] and r["unhandled"] is False
    assert r["world_update"] == "你正躺在床上，没有起身。"
    r = _act(c, "赖床")
    assert r["ok"] is True and _tools(r) == ["noop"] and r["world_update"] == "你正躺在床上，没有起身。"
    r = _act(c, "望向窗外")
    assert r["ok"] is True and _tools(r) == ["noop"] and r["world_update"] == "你躺在床上，望向窗外看了一会儿。"
    # "走到窗边" while in bed is still a noop (stays in bed).
    r = _act(c, "走到窗边看看外面")
    assert r["ok"] is True and _tools(r) == ["noop"] and r["world_update"] == "你躺在床上，望向窗外看了一会儿。"
    assert _act(c, "起床")["ok"] is True

    # Neutral/answer/noop phrases never move or send messages.
    before = c.get("/api/environment")
    for doing, note in (
        ("回答用户", "你回应着，没有做改变环境的动作。"),
        ("待在房间里回答", "你待在原地，没有走动。"),
        ("看一眼时间", "你留意了一下时间，环境没有变化。"),
        ("看了一眼时间", "你留意了一下时间，环境没有变化。"),
        ("坐在书桌旁，抬头看了一眼时间", "你待在原地，没有走动。"),
        ("回复用户", "你回应着，没有做改变环境的动作。"),
        ("noop", "你没有做改变环境的动作。"),
        ("什么都不做", "你没有做改变环境的动作。"),
        ("发呆", "你发了会儿呆，什么也没做。"),
        ("望向窗外", "你望向窗外看了一会儿。"),
    ):
        r = _act(c, doing)
        assert r["ok"] is True and r["unhandled"] is False and r["blocked"] is False, (doing, r)
        assert _tools(r) == ["noop"], (doing, r)
        assert r["world_update"] == note, (doing, r["world_update"])
    after = c.get("/api/environment")
    assert after["position"] == before["position"] and after["time"]["now"] == before["time"]["now"]
    assert c.get("/api/outbox", params={"limit": 20})["items"] == []

    # reset to room; register_prop is idempotent for same name/location.
    assert _act(c, reset=True)["ok"] is True
    r1 = _act(c, "注册道具：雨伞")
    r2 = _act(c, "注册道具：雨伞")
    assert r1["ok"] is True and r2["ok"] is True and _tools(r1) == _tools(r2) == ["register_prop"]
    assert r2["world_update"] == "注册了场景道具：雨伞（房间）。"
    props = [p for p in c.get("/api/environment")["props"] if not p["fixed"]]
    assert len(props) == 1 and props[0]["name"] == "雨伞" and props[0]["location"] == "room"
    evs = [e for e in _events(c) if e["topic"] == "prop_registered"]
    assert len(evs) == 1 and evs[0]["payload"]["props"][0]["name"] == "雨伞"

    # 看手机 twice: second call only phone_look/use_phone; no duplicate take.
    r = _act(c, "看手机")
    assert _tools(r) == ["take_phone", "phone_look", "use_phone"]
    r = _act(c, "看手机")
    assert _tools(r) == ["phone_look", "use_phone"]
    assert r["world_update"] == "手机屏幕：主屏；没有新消息。"

    # 起床 when not in bed → noop.
    r = _act(c, "起床")
    assert r["ok"] is True and r["unhandled"] is False and r["world_update"] == "你已经不在床上了。"


# ---------------------------------------------------------------------------
# 6. maintenance_act validation, direct tools, reset coherence
# ---------------------------------------------------------------------------

def test_maintenance_act_validation_direct_tools_and_reset_coherence(factory):
    srv = factory(name="plan_act_api", env=_env())
    c = srv.client

    for payload in ({}, {"tool": "nope"}, {"tool": "advance_time", "params": {"minutes": -1}},
                    {"tool": "set_clock", "params": {"datetime": "bad"}}):
        resp = c.post_response("/api/maintenance/act", payload)
        assert resp.status == 400 and resp.json.get("code") == "bad_request", (payload, resp.status, resp.json)
    assert "doing or tool is required" in c.post_response("/api/maintenance/act", {}).json["error"]
    assert "unknown maintenance tool" in c.post_response("/api/maintenance/act", {"tool": "nope"}).json["error"]

    # Tools list: 28 and includes the time/weather control tools.
    tools = c.get("/api/maintenance/tools")
    names = {t["name"] for t in tools["tools"]}
    assert tools["count"] == 28
    assert {"advance_time", "sync_weather", "set_clock", "walk_road", "sleep", "use_phone", "eat", "send_message"} <= names
    assert "待机循环" in tools["note"]

    # Direct tool: advance_time (float rounds; >7d clamps), set_clock ("T" form accepted).
    r = _act(c, tool="set_clock", params={"datetime": "2026-12-21T23:05"})
    assert r["ok"] is True and r["time"]["now"] == "2026-12-21 23:05" and r["time"]["period"] == "深夜"
    r = _act(c, tool="advance_time", params={"minutes": 1.6})
    assert r["ok"] is True and r["time"]["now"] == "2026-12-21 23:07"
    r = _act(c, tool="advance_time", params={"minutes": 99999})
    assert r["time"]["now"] == "2026-12-28 23:07" and r["time"]["day"] == 8

    # reset after taking the phone: legacy phone stays held; re-seeded body is coherent.
    assert _act(c, reset=True)["ok"] is True
    assert _act(c, "看手机")["ok"] is True
    assert _act(c, "走在路上")["ok"] is True
    assert _act(c, "注册道具：雨伞")["ok"] is True
    r = _act(c, reset=True)
    assert r["ok"] is True and r["reset"] is True
    env = c.get("/api/environment")
    assert env["position"]["scene"] == "home" and env["position"]["location"] == "room"
    assert env["time"]["now"] == "2026-12-21 22:30" and env["time"]["day"] == 1
    assert env["sleep"]["brief"] == "还没睡过" and env["today"]["summary"] == "还没做什么特别的事"
    assert [p["id"] for p in env["props"] if not p["fixed"]] == []
    # Phone was held before reset (legacy world not reset) → body holding/phone coherent.
    assert env["phone"]["held"] is True and env["dynamic"]["body"]["holding"] == "phone"
    assert env["dynamic"]["body"]["in_bed"] is False
    assert env["weather"]["enabled"] is False


# ---------------------------------------------------------------------------
# 7. Timezone & time API edges
# ---------------------------------------------------------------------------

def test_timezone_offset_non_default_and_time_edges(factory):
    srv = factory(name="tz_utc5", env=_env(
        GALAXY_CLOCK_START="2026-12-21 21:40",
        GALAXY_TIMEZONE_OFFSET_MIN="-300",
        GALAXY_TIMEZONE="America/New_York",
    ))
    c = srv.client
    env = c.get("/api/environment")
    t = env["time"]
    assert t["now"] == "2026-12-21 21:40" and t["offset_min"] == -300
    assert t["timezone"] == "UTC-05:00"
    assert t["brief"] == "2026-12-21 21:40（周一，晚上；第 1 天）"  # timezone is added by the prompt
    sysm = c.post("/api/context", {"text": "几点"})["system"]
    assert "【当前时间】2026-12-21 21:40（周一，晚上；第 1 天；UTC-05:00）。" in sysm

    # sync_real aligns to real UTC-5 (fixed offset, no DST): within 2 minutes.
    r = c.post("/api/maintenance/time", {"sync_real": True})
    real = datetime.now(timezone(timedelta(hours=-5))).replace(tzinfo=None)
    got = datetime.strptime(r["time"]["now"], "%Y-%m-%d %H:%M")
    assert abs((got - real).total_seconds()) <= 120, (r["time"]["now"], real)

    # set earlier than clock start: day stays clamped at 1.
    r = c.post("/api/maintenance/time", {"set": "2026-12-19 10:00"})
    assert r["time"]["day"] == 1 and r["time"]["now"] == "2026-12-19 10:00"
    # set future: day increments; today log resets; advance_minutes 0 accepted.
    r = c.post("/api/maintenance/time", {"set": "2026-12-23 06:45"})
    assert r["time"]["day"] == 3 and r["time"]["period"] == "清晨"
    assert c.get("/api/environment")["today"]["summary"] == "还没做什么特别的事"
    r = c.post("/api/maintenance/time", {"advance_minutes": 0})
    assert r["ok"] is True and r["time"]["now"] == "2026-12-23 06:45"
    r = c.post("/api/maintenance/time", {"advance_minutes": 60 * 24 * 7 + 30})
    assert r["time"]["now"] == "2026-12-30 06:45" and r["time"]["day"] == 10
    # invalid shapes
    for payload in ({"set": 123}, {"set": "2026-02-30 10:00"}, {"advance_minutes": -1}, {"advance_minutes": "x"}, {}):
        resp = c.post_response("/api/maintenance/time", payload)
        assert resp.status == 400 and resp.json.get("code") == "bad_request", (payload, resp.status)


# ---------------------------------------------------------------------------
# 8. Weather parsing edges + stale fallback backoff + reset/roleplay no fetch
# ---------------------------------------------------------------------------

def test_weather_parsing_edges_stale_backoff_and_no_fetch_paths(factory, weather_mocks):
    # (a) null daily values → null fields, no bogus "0~0℃"
    m = weather_mocks(payload={
        "current": _cur(),
        "daily": {"weather_code": [0], "temperature_2m_max": [None], "temperature_2m_min": [None],
                  "precipitation_probability_max": [None]},
    })
    s = factory(name="w_null", env=_weather_env(m))
    w = s.client.get("/api/environment")["weather"]
    assert w["synced"] is True
    assert w["temp_min"] is None and w["temp_max"] is None and w["precip_prob"] is None
    assert "~" not in w["description"] and "0~0" not in w["description"]
    assert "测试城：晴" in w["description"] and "当前 10℃" in w["description"]
    s.stop()

    # (b) daily-only thunder: current clear, daily thunder → thunder+rain true; current time still 晴
    m = weather_mocks(payload={
        "current": _cur(weather_code=0, precipitation=0.0),
        "daily": {"weather_code": [95], "temperature_2m_max": [3.0], "temperature_2m_min": [-2.0],
                  "precipitation_probability_max": [80]},
    })
    s = factory(name="w_daily_thunder", env=_weather_env(m))
    w = s.client.get("/api/environment")["weather"]
    assert w["condition"] == "晴" and w["daily_condition"] == "雷阵雨"
    assert w["thunder"] is True and w["rain"] is True and w["snow"] is False
    assert "有雷电" in w["description"]
    s.stop()

    # (c) WMO code families: rain 61, snow 71, unknown 999 (→ 多云), thunder 96 (hail)
    cases = [
        (61, {"condition": "小雨", "rain": True, "thunder": False, "snow": False}),
        (71, {"condition": "雪", "rain": False, "thunder": False, "snow": True}),
        (96, {"condition": "雷阵雨伴冰雹", "rain": True, "thunder": True, "snow": False}),
        (999, {"condition": "多云", "rain": False, "thunder": False, "snow": False}),
    ]
    for idx, (code, expect) in enumerate(cases):
        m = weather_mocks(payload={
            "current": _cur(weather_code=code, precipitation=2.0 if code in (61, 96) else 0.0),
            "daily": {"weather_code": [code], "temperature_2m_max": [3.0], "temperature_2m_min": [-2.0],
                      "precipitation_probability_max": [60]},
        })
        s = factory(name=f"w_code_{code}_{idx}", env=_weather_env(m))
        w = s.client.get("/api/environment")["weather"]
        for k, v in expect.items():
            assert w[k] == v, (code, k, w[k], v)
        assert w["city"] == "测试城" and w["source"] == "open-meteo"
        s.stop()

    # (d) invalid JSON / missing current / HTTP 500: refresh reports failure, env says 尚未同步
    for idx, (raw, status, label, err_sub) in enumerate((
        (b"not-json", 200, "badjson", "invalid weather JSON"),
        (b'{"daily":{}}', 200, "nocurrent", "invalid weather JSON"),
        (b"{}", 500, "http500", "HTTP 500"),
    )):
        m = weather_mocks(raw=raw, status=status)
        s = factory(name=f"w_fail_{label}_{idx}", env=_weather_env(m))
        ref = s.client.post("/api/weather/refresh")
        assert ref["ok"] is False and ref["weather"]["synced"] is False
        assert err_sub in ref["weather"]["error"]
        assert "天气尚未同步" in ref["weather"]["description"]
        env = s.client.get("/api/environment")
        assert env["weather"]["synced"] is False and "天气未同步" in env["summary"]
        s.stop()

    # (e) stale good cache + failed auto refresh → stale weather + 5-min backoff + explicit recovery
    good = {"current": _cur(temperature_2m=2.0), "daily": {"weather_code": [0], "temperature_2m_max": [5.0],
            "temperature_2m_min": [-1.0], "precipitation_probability_max": [10]}}
    m = weather_mocks(payload=good)
    s = factory(name="w_stale", env=_weather_env(m))
    c = s.client
    e = c.get("/api/environment")
    assert e["weather"]["synced"] is True and e["weather"]["stale"] is False and len(m.requests) == 1
    # Age the cache in env_kv beyond TTL, then make the mock fail.
    db = sqlite3.connect(str(Path(s.home) / "data" / "person.sqlite3"))
    row = db.execute("SELECT value_json FROM env_kv WHERE key='weather'").fetchone()
    rec = json.loads(row[0])
    rec["fetched_ms"] = rec["fetched_ms"] - 3600 * 1000 - 1000
    db.execute("UPDATE env_kv SET value_json=? WHERE key='weather'", (json.dumps(rec, ensure_ascii=False),))
    db.commit()
    db.close()
    m.status = 503
    e = c.get("/api/environment")
    w = e["weather"]
    assert w["synced"] is True and w["stale"] is True and w["condition"] == "晴"
    assert w["description"].startswith("测试城：晴") and w["temp_c"] == 2.0
    assert "HTTP 503" in w["error"]
    assert len(m.requests) == 2
    # Within the 5-minute failure backoff: keep serving stale weather, no re-fetch.
    e2 = c.get("/api/environment")
    assert e2["weather"]["stale"] is True and e2["weather"]["synced"] is True and len(m.requests) == 2
    assert "HTTP 503" in e2["weather"]["error"]
    # Explicit refresh recovers with new good data; stale clears.
    m.status = 200
    m.payload = {"current": _cur(temperature_2m=7.0), "daily": {"weather_code": [0], "temperature_2m_max": [9.0],
                "temperature_2m_min": [1.0], "precipitation_probability_max": [5]}}
    ref = c.post("/api/weather/refresh")
    assert ref["ok"] is True and ref["weather"]["synced"] is True and ref["weather"]["temp_c"] == 7.0
    e3 = c.get("/api/environment")
    assert e3["weather"]["stale"] is False and e3["weather"]["temp_c"] == 7.0 and len(m.requests) == 3
    s.stop()

    # (f) disabled weather: explicit closure, zero network; reset does not fetch;
    # roleplay chat does not fetch weather; non-roleplay context does.
    m = weather_mocks(payload=good)
    script = [{"thought": "看看", "doing": "看看四周", "speech": "好。"}]
    pth = write_mock_script(Path(str(factory.new_home("wscript"))) / "rp.json", script)
    env = _env(GALAXY_WEATHER_ENABLED="1", GALAXY_WEATHER_URL=m.url, GALAXY_WEATHER_CITY="测试城",
               GALAXY_WEATHER_TIMEOUT="2", GALAXY_MOCK_SCRIPT=str(pth))
    s = factory(name="w_nofetch", env=env)
    c = s.client
    # Reset before any env read must not trigger a weather sync.
    assert c.post("/api/maintenance/act", {"reset": True})["ok"] is True
    assert len(m.requests) == 0
    # Local time control (API + direct tools) never triggers a network fetch.
    assert c.post("/api/maintenance/time", {"advance_minutes": 5})["ok"] is True
    assert c.post("/api/maintenance/act", {"tool": "set_clock", "params": {"datetime": "2026-12-21 23:00"}})["ok"] is True
    assert c.post("/api/maintenance/act", {"tool": "advance_time", "params": {"minutes": 5}})["ok"] is True
    assert len(m.requests) == 0
    # Roleplay layered chat must not trigger network sync either.
    tid = c.post("/api/threads", {"title": "rp-weather"})["thread"]["id"]
    r = c.post("/api/chat", {"text": "看看周围", "thread_id": tid, "provider": "mock", "layered": True, "roleplay": True})
    assert r["layered"] is True and r["roleplay"] is True
    assert r["weather"]["synced"] is False and r["weather"]["enabled"] is True
    assert r["weather"]["description"] == "天气尚未同步"  # clean no-cache wording
    assert len(m.requests) == 0
    # Non-roleplay context allows sync.
    ctx = c.post("/api/context", {"text": "天气"})
    assert len(m.requests) == 1 and ctx["environment"]["weather"]["synced"] is True
    s.stop()

    # Disabled weather server: refresh says disabled, no requests.
    m = weather_mocks(payload=good)
    s = factory(name="w_off", env=_env(GALAXY_WEATHER_ENABLED="0", GALAXY_WEATHER_URL=m.url))
    ref = s.client.post("/api/weather/refresh")
    assert ref["ok"] is False and ref["weather"]["enabled"] is False
    assert "天气同步已关闭" in ref["weather"]["description"]
    assert len(m.requests) == 0
    s.stop()


# ---------------------------------------------------------------------------
# 9. Parser aliases / degraded layered outputs + prompt contract
# ---------------------------------------------------------------------------

def test_parser_aliases_derived_doing_defaults_and_prompt_contract(factory, tmp_path):
    base = _env()

    def server(name, obj):
        pth = write_mock_script(tmp_path / f"{name}.json", [obj])
        s = factory(name=name, env={**base, "GALAXY_MOCK_SCRIPT": str(pth)})
        tid = s.client.post("/api/threads", {"title": name})["thread"]["id"]
        return s, s.client.post("/api/chat", {"text": "随便", "thread_id": tid, "provider": "mock",
                                              "layered": True, "include_prompt": True})

    # (a) 想/做 aliases → thought/doing + maintenance actions
    s, r = server("alias_cn", {"想": "先看手机", "做": "看手机", "speech": "我看看手机"})
    assert r["thought"] == "先看手机" and r["doing"] == "看手机"
    assert _tools(r) == ["take_phone", "phone_look", "use_phone"]
    assert r["world_update"] == "手机屏幕：主屏；没有新消息。" and r["warnings"] == []
    s.stop()

    # (b) think/act English aliases
    s, r = server("alias_en", {"think": "check the time", "act": "看一眼时间", "speech": ""})
    assert r["thought"] == "check the time" and r["doing"] == "看一眼时间"
    assert _tools(r) == ["noop"] and r["unhandled"] is False
    s.stop()

    # (c) doing empty + actions → derived doing executed by maintenance; actions ignored warning
    s, r = server("derive_actions", {"thought": "想看手机", "actions": [{"intent": "take", "target": "phone"}], "speech": ""})
    assert r["doing"] == "take phone"
    assert _tools(r) == ["take_phone"]
    assert "consciousness_actions_ignored" in r["warnings"] and "doing_derived_from_actions" in r["warnings"]
    assert r["action_results"][0]["tool"] == "take_phone"
    s.stop()

    # (d) empty doing / no actions → default "看看周围" (look) + doing_defaulted warning
    s, r = server("default_doing", {"thought": "随便", "speech": ""})
    assert r["doing"] == "看看周围" and _tools(r) == ["look"]
    assert "doing_defaulted" in r["warnings"]
    assert r["world_update"] == "环顾四周，房间里一切如常。"
    s.stop()

    # (e) literal "noop" doing from a model → noop (not unhandled), speech preserved
    s, r = server("literal_noop", {"thought": "回答", "doing": "noop", "speech": "现在 22:30。"})
    assert r["doing"] == "noop" and _tools(r) == ["noop"] and r["unhandled"] is False
    assert r["world_update"] == "你没有做改变环境的动作。" and r["warnings"] == []
    assert r["speech"] == "现在 22:30。"
    s.stop()

    # (f) layered prompt: surroundings sections + layered contract + no legacy tool contract
    s, r = server("prompt_contract", {"thought": "看看", "doing": "看看四周", "speech": "好。"})
    sysm = r["prompt"]["system"]
    assert "## 周围环境（固定位置 + 动态变化）" in sysm
    for tag in ("【当前时间】", "【今日天气】", "【睡眠】", "【今天】", "【固定环境】", "【动态环境】"):
        assert tag in sysm, tag
    assert "【今日天气】天气同步已关闭。" in sysm
    assert "## 分层输出契约" in sysm
    assert "thought（想" in sysm and "doing（做" in sysm and "不要调用工具——你没有工具" in sysm
    assert "## 输出契约" not in sysm  # legacy contract replaced
    assert "## 显层约束" in sysm and "以【当前时间】【今日天气】【睡眠】【今天】为准" in sysm
    assert r["prompt"]["truncated"] is False and r["prompt"]["chars"] <= 11000
    s.stop()


# ---------------------------------------------------------------------------
# 10. recent_changes timestamps / roleplay exclusion + event/timeline epistemics
# ---------------------------------------------------------------------------

def test_recent_changes_timestamps_roleplay_exclusion_and_timeline_epistemics(factory, tmp_path):
    script = [
        {"thought": "看手机", "doing": "看手机", "speech": ""},
        {"thought": "出去走走", "doing": "走在路上", "speech": ""},
        {"thought": "弹琴", "doing": "弹一段钢琴", "speech": ""},
        {"thought": "睡吧", "doing": "睡觉", "speech": "睡吧"},
        {"thought": "出去走走", "doing": "走在路上", "speech": ""},
        {"thought": "看下手机", "doing": "看手机", "speech": ""},
    ]
    pth = write_mock_script(tmp_path / "epi.json", script)
    srv = factory(name="epi_timeline", env={**_env(), "GALAXY_MOCK_SCRIPT": str(pth)})
    c = srv.client
    tid = c.post("/api/threads", {"title": "事件认识论"})["thread"]["id"]

    def chat(text, **kw):
        return c.post("/api/chat", {"text": text, "thread_id": tid, "provider": "mock", "layered": True, **kw})

    r1 = chat("看下手机")
    assert r1["layered"] is True and r1["world_update"] == "手机屏幕：主屏；没有新消息。"
    env = c.get("/api/environment")
    recent = env["dynamic"]["recent_changes"]
    assert recent and all(x["at"] for x in recent), recent  # timestamps come from event occurred_at
    assert any("手机屏幕：主屏" in x["summary"] for x in recent)
    # ISO timestamp parseable
    datetime.fromisoformat(recent[-1]["at"].replace("Z", "+00:00"))
    # Pre-existing recent changes are rendered in the next prompt's surroundings section.
    ctx = c.post("/api/context", {"text": "看看", "thread_id": tid, "layered": True})
    assert "最近变化" in ctx["system"] and "手机屏幕：主屏" in ctx["system"]

    # r2: 走在路上 → world + maintenance actions; ledger has both kinds; timeline epistemics
    r2 = chat("出去走走")
    assert [a["tool"] for a in r2["actions"]] == ["put_on_shoes", "open_door", "go_out", "walk_road"]
    acts = c.get("/api/actions", params={"thread_id": tid, "limit": 50})["actions"]
    kinds = {a["kind"] for a in acts}
    assert "world" in kinds and "maintenance" in kinds and "speech" in kinds
    assert all(a["roleplay"] is False for a in acts if a["kind"] in ("world", "maintenance"))
    # action ids from response exist in ledger
    ids = {a["id"] for a in acts}
    assert all(a["action_id"] in ids for a in r2["action_results"])

    tl = _timeline(c, tid)
    by_topic = {}
    for e in tl:
        by_topic.setdefault(e["topic"], []).append(e)
    assert all(e["epistemic"] == "expressed" for e in by_topic["mind_thought"])
    assert by_topic["maintenance_result"][0]["epistemic"] == "executed"
    assert by_topic["maintenance_action"][0]["epistemic"] == "executed"
    assert by_topic["world_action"][0]["epistemic"] == "executed"
    assert by_topic["prop_registered"][0]["epistemic"] == "observed"
    assert by_topic["prop_registered"][0]["summary"].startswith("注册场景道具（street）：")

    # r3: unknown doing → maintenance_result record + summary 维护层未匹配
    r3 = chat("弹个琴")
    assert r3["unhandled"] is True and r3["actions"] == [] and "maintenance_unhandled" in r3["warnings"]
    assert "没有匹配到需要改变环境的动作" in r3["world_update"]
    tl3 = _timeline(c, tid)
    mrs = [e for e in tl3 if e["topic"] == "maintenance_result"]
    last_mr = max(mrs, key=lambda e: e["seq"])
    assert last_mr["epistemic"] == "record" and last_mr["summary"].startswith("维护层未匹配：")
    assert "弹一段钢琴" in last_mr["summary"] and "弹一段钢琴" in last_mr["state_delta"].get("world_update", "")

    # r4: dream state? In the street at 22:5x → sleep blocked (pending); no real standby_loop.
    r4 = chat("我睡了")
    assert r4["blocked"] is True and r4["missing"] == ["回家", "换鞋", "洗脸", "刷牙", "走到卧室床边"]
    assert "还在街上" in r4["scene_description"]
    assert r4["world_update"] == r4["scene_description"]
    assert r4["speech"] == r4["scene_description"] and r4["consciousness_speech"] == "睡吧"
    tl4 = _timeline(c, tid)
    last_mr = max((e for e in tl4 if e["topic"] == "maintenance_result"), key=lambda e: e["seq"])
    assert last_mr["epistemic"] == "pending" and last_mr["state_delta"]["blocked"] is True
    assert not [e for e in tl4 if e["topic"] == "standby_loop"]
    # blocked sleep turn: top-level sleep falls back to the sleep view (no standby `ran`)
    assert r4["sleep"]["brief"] == "还没睡过" and "ran" not in r4["sleep"]

    # Reset (phone stays held in the legacy world; env re-seeded home/room), then
    # roleplay walk from home: simulated 4-tool plan, street props are registered
    # only as roleplay audit events and are rolled back; no roleplay event leaks
    # into recent_changes; env/time/props stay identical.
    assert _act(c, reset=True)["ok"] is True
    snap = c.get("/api/environment")
    assert snap["phone"]["held"] is True and snap["dynamic"]["body"]["holding"] == "phone"
    rp = chat("出去走走", roleplay=True)
    assert rp["roleplay"] is True and rp["doing"] == "走在路上"
    assert [a["tool"] for a in rp["actions"]] == ["put_on_shoes", "open_door", "go_out", "walk_road"]
    assert all(a["simulated"] is True for a in rp["actions"])
    after = c.get("/api/environment")
    assert after["position"] == snap["position"] and after["time"] == snap["time"]
    assert after["props"] == snap["props"]
    assert after["dynamic"]["recent_changes"] == snap["dynamic"]["recent_changes"]
    # Roleplay 看手机 (phone already held): world_action (phone_look) + maintenance_action
    # (use_phone) both simulated; phone screen/state restored.
    rp2 = chat("看下手机", roleplay=True)
    assert rp2["roleplay"] is True and rp2["doing"] == "看手机"
    assert [a["tool"] for a in rp2["actions"]] == ["phone_look", "use_phone"]
    assert all(a["simulated"] is True for a in rp2["actions"])
    after2 = c.get("/api/environment")
    assert after2["position"] == snap["position"] and after2["time"] == snap["time"]
    assert after2["phone"] == snap["phone"] and after2["dynamic"]["body"] == snap["dynamic"]["body"]
    assert after2["dynamic"]["recent_changes"] == snap["dynamic"]["recent_changes"]
    tlrp = _timeline(c, tid)
    rp_events = [e for e in tlrp if e["roleplay"] is True and e["topic"] in (
        "mind_thought", "maintenance_result", "maintenance_action", "world_action", "prop_registered")]
    assert rp_events and all(e["epistemic"] == "roleplay" for e in rp_events)
    topics = {e["topic"] for e in rp_events}
    assert {"mind_thought", "maintenance_result", "maintenance_action", "world_action", "prop_registered"} <= topics, topics

    # Real sleep after coherent prep at home (phone in hand → auto put_phone):
    # 22:30 + prep 17 = 22:47, +1 put_phone = 22:48 → 07:00 next day = 492 min.
    _prep(c, ("换鞋", "洗脸", "刷牙", "去卧室"))
    r = _act(c, "睡觉", thread_id=tid)
    assert r["ok"] is True and r["blocked"] is False
    assert r["sleep"]["ran"] is True
    assert r["sleep"]["from"] == "2026-12-21 22:48" and r["sleep"]["sleep_minutes"] == 492
    assert r["sleep"]["quality"] == "morning" and r["sleep"]["woke_at"] == "2026-12-22 07:00"
    assert "把手机放回了书桌" in r["world_update"]
    tl5 = _timeline(c, tid)
    sb = [e for e in tl5 if e["topic"] == "standby_loop"]
    assert sb and sb[-1]["epistemic"] == "executed" and sb[-1]["summary"].startswith("待机到早上：")
    assert sb[-1]["state_delta"]["woke_early"] is False and sb[-1]["state_delta"]["awake_reason"] == "morning"
    srv.stop()


# ---------------------------------------------------------------------------
# 11. Direct maintenance tool params, reply-without-payload, weather neutral,
#     strict parse_local, time APIs never fetch weather, rest/sleep brief
# ---------------------------------------------------------------------------

def test_direct_tools_preserve_params_and_message_routing(factory):
    srv = factory(name="details_direct", env=_env())
    c = srv.client

    # send_message direct tool: channel + recipient + content are preserved.
    r = _act(c, tool="send_message", params={"content": "晚上好", "channel": "qq", "to": "阿青"})
    assert r["ok"] is True and r["doing"] == "发消息到qq给阿青：晚上好"
    assert "Outbox（qq→阿青）" in r["world_update"]
    items = c.get("/api/outbox", params={"limit": 20})["items"]
    assert [(i["target"].get("channel"), i["target"].get("to"), i["content"]) for i in items] == [("qq", "阿青", "晚上好")]

    r = _act(c, tool="send_message", params={"content": "微信消息", "channel": "wechat"})
    assert r["ok"] is True and r["doing"] == "发消息到微信：微信消息"
    items = c.get("/api/outbox", params={"limit": 20})["items"]
    assert any(i["target"].get("channel") == "wechat" and i["target"].get("to") == "user" and i["content"] == "微信消息" for i in items)

    r = _act(c, tool="send_message", params={"content": "默认通道"})
    assert r["ok"] is True and r["doing"] == "发消息：默认通道"
    items = c.get("/api/outbox", params={"limit": 20})["items"]
    assert any(i["target"].get("channel") == "web" and i["target"].get("to") == "user" and i["content"] == "默认通道" for i in items)

    # register_prop direct tool: explicit location (encoded as 注册道具：name@loc).
    r = _act(c, tool="register_prop", params={"name": "雨伞", "location": "kitchen"})
    assert r["ok"] is True and r["world_update"] == "注册了场景道具：雨伞（厨房）。"
    props = [p for p in c.get("/api/environment")["props"] if not p["fixed"]]
    assert [(p["name"], p["location"]) for p in props] == [("雨伞", "kitchen")]

    # take_item / put_item direct tool: target + container preserved (book → pot;
    # fish from hand → fridge); observations are localized.
    r = _act(c, tool="take_item", params={"target": "book"})
    assert r["ok"] is True and _world_obj(c, "book")["location"] == "held"
    r = _act(c, tool="put_item", params={"target": "book", "container": "pot"})
    assert r["ok"] is True and r["world_update"] == "把书放进了锅。"
    assert next(x for x in c.get("/api/world")["containers"] if x["id"] == "pot")["inventory"] == ["book"]
    r = _act(c, tool="take_item", params={"target": "fridge_fish_01"})
    assert r["ok"] is True and _world_obj(c, "fridge_fish_01")["location"] == "held"
    r = _act(c, tool="put_item", params={"target": "fridge_fish_01", "container": "fridge"})
    assert r["ok"] is True and r["world_update"] == "把鱼放进了冰箱。"
    assert next(x for x in c.get("/api/world")["containers"] if x["id"] == "fridge")["inventory"] == ["fridge_fish_01"]

    # put_item default container = desk; non-number advance_time params rejected.
    r = _act(c, tool="take_item", params={"target": "pot"})
    assert r["ok"] is True and _world_obj(c, "pot")["location"] == "held"
    r = _act(c, tool="put_item", params={"target": "pot"})
    assert r["ok"] is True and r["world_update"] == "把锅放到了书桌。"  # surface placement (target pot → desk)
    assert _world_obj(c, "pot")["location"] == "desk"
    resp = c.post_response("/api/maintenance/act", {"tool": "advance_time", "params": {"minutes": "x"}})
    assert resp.status == 400 and resp.json.get("code") == "bad_request"


def test_reply_without_payload_weather_neutral_and_parse_local_strict(factory):
    srv = factory(name="details_reply_parse", env=_env())
    c = srv.client

    # "回应他" without a payload is an explicit message verb → default content "好的"
    # (not an answer-only noop, not the literal verb text).
    r = _act(c, "回应他")
    assert r["ok"] is True and _tools(r) == ["send_message"] and "Outbox（web→user）" in r["world_update"]
    items = c.get("/api/outbox", params={"limit": 20})["items"]
    assert [i["content"] for i in items] == ["好的"]
    r = _act(c, "回应他：马上到")
    assert r["ok"] is True and _tools(r) == ["send_message"]
    items = c.get("/api/outbox", params={"limit": 20})["items"]
    assert sorted(i["content"] for i in items) == ["好的", "马上到"]

    # Weather observation phrases are neutral noops with the weather note.
    for doing in ("看天气", "看看天气", "查看天气"):
        r = _act(c, doing)
        assert r["ok"] is True and r["unhandled"] is False and _tools(r) == ["noop"], (doing, r)
        assert r["world_update"] == "你留意了一下天气，环境没有变化。", (doing, r["world_update"])

    # parse_local: reject trailing junk / malformed seconds; accept optional :SS.
    for bad in ("2026-12-22 10:00xyz", "2026-12-22 10:00:5", "2026-12-22 10:00:59x", "2026-12-22 10:00x"):
        resp = c.post_response("/api/maintenance/time", {"set": bad})
        assert resp.status == 400 and resp.json.get("code") == "bad_request", (bad, resp.status, resp.json)
    ok = c.post("/api/maintenance/time", {"set": "2026-12-22 10:00:59"})
    assert ok["ok"] is True and ok["time"]["now"] == "2026-12-22 10:00" and ok["time"]["date"] == "2026-12-22"


def test_rest_lie_in_bed_brief_and_prompt_dedupe(factory):
    srv = factory(name="details_rest_brief", env=_env())
    c = srv.client

    # 休息 → lying in bed awake: brief must not claim last night's sleep (fresh: 还没睡过).
    r = _act(c, "休息")
    assert r["ok"] is True and r["environment"]["dynamic"]["body"]["in_bed"] is True
    sleep = r["environment"]["sleep"]
    assert sleep["in_bed"] is True and sleep["brief"] == "现在躺在床上醒着（还没睡着）"
    assert sleep["awake_reason"] == ""
    sysm = c.post("/api/context", {"text": "现在怎样", "layered": True})["system"]
    assert "【睡眠】现在躺在床上醒着（还没睡着）。" in sysm
    assert "；现在躺在床上醒着。" not in sysm  # no duplicated suffix
    r = _act(c, "起床")
    assert c.get("/api/environment")["sleep"]["brief"] == "还没睡过"

    # After a natural morning wake, resting again must not misreport the last night.
    _prep(c)
    r = _act(c, "睡觉")
    assert r["sleep"]["quality"] == "morning" and r["environment"]["dynamic"]["body"]["in_bed"] is False
    r = _act(c, "休息")
    sleep = r["environment"]["sleep"]
    assert r["environment"]["dynamic"]["body"]["in_bed"] is True
    assert sleep["brief"] == "现在躺在床上醒着（还没睡着）", sleep["brief"]
    sysm = c.post("/api/context", {"text": "现在怎样", "layered": True})["system"]
    assert "【睡眠】现在躺在床上醒着（还没睡着）。" in sysm
    assert "昨夜" not in sysm
    r = _act(c, "起床")
    sleep = c.get("/api/environment")["sleep"]
    assert "昨夜" in sleep["brief"] and "自然醒" in sleep["brief"] and "躺在床上醒着" not in sleep["brief"]


# ---------------------------------------------------------------------------
# 12. Timeline world_observed payloads, phone AI-view masking on put-back,
#     v1 first-turn history dedupe, DSH cross-topic idempotency keys
# ---------------------------------------------------------------------------

def test_world_observed_timeline_summary_and_phone_ai_mask(factory):
    srv = factory(name="details_ai_mask", env=_env())
    c = srv.client
    tid = c.post("/api/threads", {"title": "AI 视图遮蔽"})["thread"]["id"]

    _act(c, "看手机", thread_id=tid)
    obs_tl = c.get("/api/timeline", params={"thread_id": tid, "limit": 100})["items"]
    wos = [e for e in obs_tl if e["topic"] == "world_observed" and e["state_delta"].get("intent") == "phone_look"]
    assert wos, "phone_look should emit world_observed"
    assert wos[0]["summary"] == "感知：手机屏幕亮了，没有新消息"
    assert wos[0]["state_delta"]["text"] == "手机屏幕亮了，没有新消息"
    assert wos[0]["state_delta"]["target"] == "phone" and wos[0]["epistemic"] == "observed"
    # Generic world observation (look) also carries observation text in summary/delta.
    _act(c, "环顾四周", thread_id=tid)
    obs_tl = c.get("/api/timeline", params={"thread_id": tid, "limit": 100})["items"]
    looks = [e for e in obs_tl if e["topic"] == "world_observed" and e["state_delta"].get("intent") == "look"]
    assert looks and looks[-1]["summary"] == "感知：环顾四周，房间里一切如常"
    assert looks[-1]["state_delta"]["text"] == "环顾四周，房间里一切如常"

    # Put the phone back: AI timeline view masks all phone world actions/observations
    # (take count / phone screen / delivered ids), observer view keeps them.
    _act(c, "放下手机", thread_id=tid)
    obs_json = json.dumps(c.get("/api/timeline", params={"thread_id": tid, "limit": 100})["items"], ensure_ascii=False)
    ai_items = c.get("/api/timeline", params={"thread_id": tid, "limit": 100, "view": "ai"})["items"]
    ai_json = json.dumps(ai_items, ensure_ascii=False)
    assert "拿到了手机" in obs_json and "手机屏幕亮了" in obs_json
    assert "拿到了手机" not in ai_json and "手机屏幕亮了" not in ai_json
    assert not [e for e in ai_items if e["topic"] == "world_action" and e["state_delta"].get("target") == "phone"]
    assert not [e for e in ai_items if e["topic"] == "world_observed" and e["state_delta"].get("target") == "phone"]
    # Non-phone world events remain visible in AI view.
    assert any(e["topic"] == "world_observed" and e["state_delta"].get("intent") == "look" for e in ai_items)


def test_v1_first_turn_history_has_single_current_user(factory):
    srv = factory(name="details_v1")
    c = srv.client
    # Single user message + system → prompt.messages has exactly one user entry.
    r = c.post("/v1/chat/completions", {
        "model": "galaxy-v0.1",
        "messages": [{"role": "system", "content": "SYS_MARKER_V1"}, {"role": "user", "content": "唯一一句"}],
        "galaxy": {"include_prompt": True},
    })
    assert r["galaxy"]["thread_id"].startswith("thr_")
    prompt = r["galaxy"]["prompt"]
    msgs = prompt["messages"]
    assert [(m["role"], m["content"]) for m in msgs] == [("user", "唯一一句")], msgs
    assert any("SYS_MARKER_V1" in s["text"] for s in prompt["sections"] if s["name"] == "extra_system")

    # Multi-turn fresh thread: current user appears once; prior user+assistant kept.
    r2 = c.post("/v1/chat/completions", {
        "model": "galaxy-v0.1",
        "messages": [
            {"role": "user", "content": "第一句"},
            {"role": "assistant", "content": "上一句回复"},
            {"role": "user", "content": "第二句"},
        ],
        "galaxy": {"include_prompt": True},
    })
    msgs2 = r2["galaxy"]["prompt"]["messages"]
    assert [(m["role"], m["content"]) for m in msgs2] == [("user", "第一句"), ("assistant", "上一句回复"), ("user", "第二句")], msgs2


def test_dsh_prepare_observe_shared_key_does_not_collide(factory):
    srv = factory(name="details_dsh_key", env=_env())
    c = srv.client
    # prepare first → observe with the same key: namespaced key, responds ok, reused on repeat.
    tid = c.post("/api/threads", {"title": "DSH 幂等键"})["thread"]["id"]
    p1 = c.post("/api/dsh/prepare", {"thread_id": tid, "text": "第一句", "idempotency_key": "shared-key-1"})
    assert p1["ok"] is True and p1.get("reused") is False
    o1 = c.post("/api/dsh/observe", {"thread_id": tid, "text": "回复一", "idempotency_key": "shared-key-1"})
    assert o1["ok"] is True and o1.get("reused") is False
    o2 = c.post("/api/dsh/observe", {"thread_id": tid, "text": "回复一", "idempotency_key": "shared-key-1"})
    assert o2["ok"] is True and o2.get("reused") is True and o2["event_id"] == o1["event_id"]
    p2 = c.post("/api/dsh/prepare", {"thread_id": tid, "text": "第一句", "idempotency_key": "shared-key-1"})
    assert p2["ok"] is True and p2.get("reused") is True and p2["user_event_id"] == p1["user_event_id"]

    # observe first → prepare with same key on a fresh thread: user event gets ":user"
    # key, repeat prepare reuses it (no 500 / UNIQUE violation).
    tid2 = c.post("/api/threads", {"title": "DSH 幂等键2"})["thread"]["id"]
    o3 = c.post("/api/dsh/observe", {"thread_id": tid2, "text": "先写回", "idempotency_key": "shared-key-2"})
    assert o3["ok"] is True and o3.get("reused") is False
    p3 = c.post("/api/dsh/prepare", {"thread_id": tid2, "text": "后准备", "idempotency_key": "shared-key-2"})
    assert p3["ok"] is True and p3.get("reused") is False and p3["user_event_id"].startswith("evt_")
    p4 = c.post("/api/dsh/prepare", {"thread_id": tid2, "text": "后准备", "idempotency_key": "shared-key-2"})
    assert p4["ok"] is True and p4.get("reused") is True and p4["user_event_id"] == p3["user_event_id"]


def test_negated_doing_is_noop_not_action(factory):
    """Real-model neutral doings often phrase actions negatively ("待在原地，
    没有躺下", "没有出门"); negated verbs must not move/sleep/send. Also a
    punctuation boundary ends negation scope ("不困，想睡觉" is positive)."""
    srv = factory(name="details_negation", env=_env())
    c = srv.client
    before = c.get("/api/environment")
    for doing, note in (
        ("待在原地，没有躺下", "你待在原地，没有走动。"),
        ("没有出门", "你回应着，没有做改变环境的动作。"),
        ("不想出门", "你回应着，没有做改变环境的动作。"),
        ("不睡觉", "你回应着，没有做改变环境的动作。"),
        ("不想起床", "你回应着，没有做改变环境的动作。"),
        ("没有看手机", "你回应着，没有做改变环境的动作。"),
        ("没有吃饭", "你回应着，没有做改变环境的动作。"),
    ):
        r = _act(c, doing)
        assert r["ok"] is True and r["unhandled"] is False and r["blocked"] is False, (doing, r)
        assert _tools(r) == ["noop"], (doing, r)
        assert r["world_update"] == note, (doing, r["world_update"])
    after = c.get("/api/environment")
    assert after["position"] == before["position"]
    assert after["time"]["now"] == before["time"]["now"]
    assert after["dynamic"]["body"]["in_bed"] is False and after["phone"]["held"] is False
    # Window-watching doings (real model: "走到窗边看看外面") are noop observations.
    r = _act(c, "走到窗边看看外面")
    assert r["ok"] is True and r["unhandled"] is False and _tools(r) == ["noop"]
    assert r["world_update"] == "你走到窗边，看了看外面。"
    assert c.get("/api/environment")["position"] == after["position"]

    # Punctuation ends the negation scope: "不困，想睡觉" is a positive sleep intent
    # (blocked at room for missing wash/brush/bedroom, not noop).
    r = _act(c, "不困，想睡觉")
    assert r["blocked"] is True and r["missing"] == ["洗脸", "刷牙", "走到卧室床边"], r

    # "准备睡觉" is lying down to get ready (rest, in bed awake), not a full
    # standby sleep: no standby run, sleep.last stays empty, time only +32 min.
    r = _act(c, "准备睡觉")
    assert r["ok"] is True and _tools(r) == ["move_to", "rest"], r
    env = r["environment"]
    assert env["dynamic"]["body"]["in_bed"] is True
    assert env["sleep"]["brief"] == "现在躺在床上醒着（还没睡着）" and env["sleep"]["last"] == {}
    assert env["time"]["now"] == "2026-12-21 23:02", env["time"]["now"]
    # After coherent prep at bedtime, "躺到床上准备睡觉" → bedroom + rest (+32 min),
    # never jump to 07:00; brief stays "awake in bed", no standby record.
    assert _act(c, reset=True)["ok"] is True
    _prep(c)
    r = _act(c, "躺到床上准备睡觉")
    assert r["ok"] is True and r["blocked"] is False and _tools(r) == ["move_to", "rest"], r
    env = r["environment"]
    assert env["dynamic"]["body"]["in_bed"] is True
    assert env["sleep"]["brief"] == "现在躺在床上醒着（还没睡着）" and env["sleep"]["last"] == {}
    assert env["time"]["now"] == "2026-12-21 23:19", env["time"]["now"]
