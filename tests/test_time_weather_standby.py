"""In-world time, network-synced weather and the maintenance standby loop.

Requirements covered:
- The surroundings context clearly marks the current time; the in-world clock
  starts from real local time (or GALAXY_CLOCK_START), advances with maintenance
  actions, and can be set/advanced via POST /api/maintenance/time.
- Today's weather is synced from the network (Open-Meteo compatible JSON),
  cached, exposed in /api/environment + the prompt, and refreshable; failures
  degrade gracefully (no fabrication).
- After `doing=睡觉` passes continuity checks, the maintenance layer runs the
  standby loop until next morning 07:00 (daytime sleep = 2h nap) and may
  probabilistically wake the agent, changing world state:
    * thunder — only when the synced weather says thunder;
    * phone — only when unanswered phone notifications are waiting;
    * insomnia — probability increased by today's behavior (daytime naps, late
      phone use, re-sleeping after a night wake);
  the wake reason/evidence is recorded in `standby_loop` events + `sleep` state,
  and the prompt's 【睡眠】/【当前时间】 reflect it.
"""

from __future__ import annotations

import datetime as _dt
import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import pytest

from galaxy_test_servers import ServerFactory


# ---------------------------------------------------------------------------
# Local mock Open-Meteo server (hermetic weather sync tests)
# ---------------------------------------------------------------------------

WEEKDAYS = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]


class WeatherState:
    def __init__(self, code: int = 0, daily_code: int | None = None, fail: bool = False):
        self.code = code
        self.daily_code = code if daily_code is None else daily_code
        self.fail = fail
        self.requests: list[dict] = []

    def payload(self) -> dict:
        return {
            "latitude": 39.9,
            "longitude": 116.4,
            "generationtime_ms": 0.5,
            "utc_offset_seconds": 28800,
            "timezone": "Asia/Shanghai",
            "timezone_abbreviation": "GMT+8",
            "current": {
                "time": "2026-12-21T22:00",
                "interval": 900,
                "temperature_2m": -3.0,
                "relative_humidity_2m": 47,
                "apparent_temperature": -7.0,
                "precipitation": 0.0,
                "weather_code": self.code,
                "wind_speed_10m": 3.5,
            },
            "daily": {
                "time": ["2026-12-21"],
                "weather_code": [self.daily_code],
                "temperature_2m_max": [5.2],
                "temperature_2m_min": [-3.4],
                "precipitation_probability_max": [80],
            },
        }


class _WeatherHandler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        state: WeatherState = self.server.state
        parsed = urlparse(self.path)
        state.requests.append({"path": parsed.path, "query": parse_qs(parsed.query)})
        if state.fail:
            body = b'{"error":"weather down"}'
            self.send_response(503)
        else:
            body = json.dumps(state.payload()).encode("utf-8")
            self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # quiet
        pass


@contextmanager
def mock_weather(state: WeatherState):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _WeatherHandler)
    srv.state = state
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}/v1/forecast"
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def factory():
    f = ServerFactory()
    try:
        yield f
    finally:
        f.close()


def _server(factory, name, *, env=None, script=None):
    base = {
        "GALAXY_CLOCK_START": "2026-12-21 22:30",
        "GALAXY_STANDBY_THUNDER_PROB": "0",
        "GALAXY_STANDBY_MESSAGE_PROB": "0",
        "GALAXY_STANDBY_INSOMNIA_PROB": "0",
    }
    if env:
        base.update(env)
    kwargs = {"name": name, "env": base}
    if script is not None:
        kwargs["script"] = script
    return factory(**kwargs)


def _act(c, doing=None, **kw):
    body = dict(kw)
    if doing is not None:
        body["doing"] = doing
    return c.post("/api/maintenance/act", body)


def _prep_sleep(c):
    """Reach a coherent sleep-ready state (home, shoes off, washed, bedroom)."""
    for doing in ("换鞋", "洗脸", "刷牙", "去卧室"):
        r = _act(c, doing)
        assert r["ok"] is True and r["blocked"] is False, (doing, r)


def _today_plus8():
    return _dt.datetime.now(_dt.timezone(_dt.timedelta(hours=8)))


# ---------------------------------------------------------------------------
# 1. Time concept: surroundings context + action durations + manual control
# ---------------------------------------------------------------------------

def test_clock_context_action_durations_and_manual_time(factory):
    srv = _server(
        factory,
        "clock_basic",
        env={"GALAXY_CLOCK_START": "2026-12-21 21:40"},
        script=[{"thought": "看看四周", "doing": "环顾四周", "speech": "好。"}],
    )
    c = srv.client

    env = c.get("/api/environment")
    t = env["time"]
    assert t["now"] == "2026-12-21 21:40" and t["date"] == "2026-12-21" and t["time"] == "21:40"
    assert t["weekday"] == "周一" and t["period"] == "晚上" and t["day"] == 1
    assert "北京时间" in t["timezone"] and "UTC+08:00" in t["timezone"]
    assert t["brief"] == "2026-12-21 21:40（周一，晚上；第 1 天）"
    # Weather sync is disabled by the hermetic test harness: no fabrication.
    assert env["weather"]["enabled"] is False and env["weather"]["synced"] is False
    assert "关闭" in env["weather"]["description"]
    assert env["sleep"]["brief"] == "还没睡过" and env["sleep"]["asleep"] is False
    assert "2026-12-21 21:40" in env["summary"] and "晚上" in env["summary"]

    # The prompt clearly marks the current time + weather + sleep + behavior.
    ctx = c.post("/api/context", {"text": "现在几点了？"})
    sys = ctx["system"]
    assert "【当前时间】2026-12-21 21:40（周一，晚上；第 1 天；北京时间（UTC+08:00））" in sys
    assert "【今日天气】天气同步已关闭" in sys
    assert "【睡眠】还没睡过" in sys
    assert "【今天】还没做什么特别的事" in sys
    assert "是环境事实" in sys and "时间随行动推进" in sys and "天气来自网络同步" in sys
    assert "以【当前时间】【今日天气】【睡眠】【今天】为准" in sys

    # Maintenance actions advance the in-world clock by their durations.
    steps = [
        ("环顾四周", 2, "21:42"),
        ("看手机", 5, "21:47"),
        ("放下手机", 1, "21:48"),
        ("吃个饭", 20, "22:08"),
    ]
    for doing, _mins, expect in steps:
        r = _act(c, doing)
        assert r["ok"] is True and r["blocked"] is False, (doing, r)
        assert r["environment"]["time"]["time"] == expect, (doing, r["environment"]["time"])
        assert r["environment"]["time"]["date"] == "2026-12-21"
    after = c.get("/api/environment")
    assert after["time"]["time"] == "22:08" and after["position"]["location"] == "kitchen"
    log = after["today"]
    assert log["counts"]["phone_uses"] == 1 and log["counts"]["late_phone"] == 1
    assert log["counts"]["meals"] == 1
    assert "看手机 1 次" in log["summary"] and "吃饭 1 次" in log["summary"]
    assert "深夜看手机 1 次" in log["summary"]

    # Manual clock control (tests/UI/adapters): advance, set, sync real, reject bad.
    r = c.post("/api/maintenance/time", {"advance_minutes": 20})
    assert r["ok"] is True and r["time"]["time"] == "22:28" and r["time"]["day"] == 1
    r = c.post("/api/maintenance/time", {"set": "2026-12-22 08:15"})
    assert r["ok"] is True
    t = r["time"]
    assert t["now"] == "2026-12-22 08:15" and t["weekday"] == "周二" and t["period"] == "早上"
    assert t["day"] == 2 and t["date"] == "2026-12-22"
    env = c.get("/api/environment")
    # New day: today's behavior log rolled over (yesterday archived, not shown now).
    assert env["today"]["date"] == "2026-12-22" and "还没做什么特别的事" in env["today"]["summary"]
    assert env["today"]["counts"]["meals"] == 0
    ctx2 = c.post("/api/context", {"text": "早上好"})
    assert "【当前时间】2026-12-22 08:15（周二，早上；第 2 天；北京时间（UTC+08:00））" in ctx2["system"]

    r = c.post("/api/maintenance/time", {"sync_real": True})
    now8 = _today_plus8()
    real_time = _dt.datetime.fromisoformat(r["time"]["now"])
    assert abs((real_time - now8.replace(tzinfo=None)).total_seconds()) < 180
    assert r["time"]["date"] == now8.strftime("%Y-%m-%d")

    bad = c.post("/api/maintenance/time", {"set": "not-a-time"}, expect=400)
    assert bad["code"] == "bad_request"
    empty = c.post("/api/maintenance/time", {}, expect=400)
    assert empty["code"] == "bad_request"

    # Tools: advance_time / set_clock direct maintenance tools + tool list.
    tools = c.get("/api/maintenance/tools")
    names = {t["name"] for t in tools["tools"]}
    assert {"advance_time", "sync_weather", "set_clock"} <= names
    assert tools["count"] == 28
    assert "待机循环" in tools["note"]

    r = _act(c, reset=True)
    assert r["ok"] is True and r["environment"]["time"]["now"] == "2026-12-21 21:40"
    r = _act(c, tool="advance_time", params={"minutes": 10})
    assert r["ok"] is True and r["time"]["time"] == "21:50"
    r = _act(c, tool="set_clock", params={"datetime": "2026-12-21 23:05"})
    assert r["ok"] is True and r["time"]["time"] == "23:05" and r["time"]["period"] == "深夜"

    # Layered chat response carries time + environment.
    tid = c.post("/api/threads", {"title": "时间"})["thread"]["id"]
    chat = c.post("/api/chat", {"text": "看看周围", "thread_id": tid, "provider": "mock", "layered": True})
    assert chat["layered"] is True
    assert chat["time"]["now"] == chat["environment"]["time"]["now"]
    assert chat["environment"]["time"]["time"] == "23:07"  # look = 2 min
    assert chat["time"]["date"] == "2026-12-21"

    state = c.get("/api/state")
    assert state["environment"]["time"]["now"] == "2026-12-21 23:07"


# ---------------------------------------------------------------------------
# 2. Network-synced weather (mock Open-Meteo): cache, prompt, failure fallback
# ---------------------------------------------------------------------------

def test_weather_sync_network_cache_prompt_and_failure(factory):
    state = WeatherState(code=95, daily_code=95)  # thunderstorm
    with mock_weather(state) as url:
        env = {
            "GALAXY_WEATHER_ENABLED": "1",
            "GALAXY_WEATHER_URL": url,
            "GALAXY_WEATHER_CITY": "测试城",
            "GALAXY_WEATHER_TIMEOUT": "5",
            "GALAXY_WEATHER_TTL_SEC": "1800",
        }
        srv = _server(
            factory,
            "weather_mock",
            env=env,
            script=[{"thought": "看看天气", "doing": "环顾四周", "speech": "今天有雷雨。"}],
        )
        c = srv.client

        # /api/state does not trigger network sync (preview-safe); weather unsynced.
        state_before = c.get("/api/state")
        assert state_before["environment"]["weather"]["synced"] is False
        assert state_before["environment"]["weather"]["enabled"] is True
        assert state.requests == []
        ctx0 = c.post("/api/context", {"text": "今天天气？"})
        assert state.requests, "context should allow a weather sync"
        assert len(state.requests) == 1

        # Reset the cache marker wasn't needed: first environment call uses cache.
        envr = c.get("/api/environment")
        assert len(state.requests) == 1
        w = envr["weather"]
        assert w["synced"] is True and w["city"] == "测试城"
        assert w["condition"] == "雷阵雨" and w["code"] == 95
        assert w["thunder"] is True and w["rain"] is True and w["snow"] is False
        assert w["temp_c"] == -3.0 and w["temp_min"] == -3.4 and w["temp_max"] == 5.2
        assert w["humidity"] == 47 and w["wind_kmh"] == 3.5 and w["precip_prob"] == 80.0
        assert "测试城：雷阵雨" in w["description"]
        assert "-3.4~5.2℃" in w["description"] and "当前 -3℃" in w["description"]
        assert "有雷电" in w["description"] and "网络同步" in w["description"]
        assert w["source"] == "open-meteo"
        q = state.requests[0]["query"]
        assert q["latitude"] == ["39.9042"] and q["longitude"] == ["116.4074"]
        assert q["forecast_days"] == ["1"] and q["timezone"] == ["Asia/Shanghai"]
        assert "weather_code" in q["current"][0] and "temperature_2m_max" in q["daily"][0]

        # Prompt: 【今日天气】 with the synced description; no extra fetch while cached.
        ctx = c.post("/api/context", {"text": "今天天气怎么样？"})
        assert len(state.requests) == 1
        assert "【今日天气】测试城：雷阵雨" in ctx["system"]
        assert "有雷电" in ctx["system"] and "网络同步" in ctx["system"]

        # Explicit refresh hits the network again; cache stays consistent.
        ref = c.post("/api/weather/refresh", {})
        assert ref["ok"] is True and ref["weather"]["synced"] is True
        assert len(state.requests) == 2
        assert ref["environment"]["weather"]["condition"] == "雷阵雨"

        # Layered chat carries weather in response + environment.
        tid = c.post("/api/threads", {"title": "天气"})["thread"]["id"]
        chat = c.post("/api/chat", {"text": "今天天气怎么样", "thread_id": tid, "provider": "mock", "layered": True})
        assert chat["weather"]["synced"] is True and chat["weather"]["thunder"] is True
        assert "测试城" in chat["weather"]["description"]
        assert chat["environment"]["weather"]["condition"] == "雷阵雨"
        assert chat["speech"] == "今天有雷雨。"

        # Failure: graceful degradation, never fabricate; recovery works.
        state.fail = True
        failed = c.post("/api/weather/refresh", {})
        assert failed["ok"] is False
        fw = failed["weather"]
        assert fw["synced"] is False and "尚未同步" in fw["description"]
        envr = c.get("/api/environment")
        assert envr["weather"]["synced"] is False and "尚未同步" in envr["weather"]["description"]
        ctxf = c.post("/api/context", {"text": "天气"})
        # Cache now holds the failure record; prompt must not claim weather facts.
        assert "【今日天气】天气尚未同步" in ctxf["system"]
        reqs = len(state.requests)
        c.get("/api/environment")
        assert len(state.requests) == reqs, "failed cache must not refetch within retry window"

        state.fail = False
        ok = c.post("/api/weather/refresh", {})
        assert ok["ok"] is True and ok["weather"]["synced"] is True
        assert c.get("/api/environment")["weather"]["thunder"] is True


# ---------------------------------------------------------------------------
# 3. Standby loop: natural morning wake, time flow, event records
# ---------------------------------------------------------------------------

def test_standby_natural_morning_wake_and_prompt(factory):
    srv = _server(factory, "standby_morning", env={"GALAXY_CLOCK_START": "2026-12-21 22:30"})
    c = srv.client
    tid = c.post("/api/threads", {"title": "自然醒"})["thread"]["id"]
    _prep_sleep(c)
    env = c.get("/api/environment")
    assert env["position"]["location"] == "bedroom"
    assert env["dynamic"]["body"]["shoes_on"] is False and env["dynamic"]["body"]["face_washed"] is True
    assert env["dynamic"]["body"]["teeth_brushed"] is True
    # prep actions consumed real time: 换鞋(2+1)+洗脸(2+5)+刷牙(2+3)+去卧室(2) = 17 min
    assert env["time"]["time"] == "22:47" and env["time"]["day"] == 1
    start_time = env["time"]["now"]
    start_hm = env["time"]["time"]

    r = c.post("/api/maintenance/act", {"doing": "睡觉", "thread_id": tid})
    assert r["ok"] is True and r["blocked"] is False
    s = r["sleep"]
    assert s["quality"] == "morning" and s["awake_reason"] == "morning" and s["woke_early"] is False
    assert s["started_at"] == start_time and s["woke_at"] == "2026-12-22 07:00"
    assert s["planned_wake_at"] == "2026-12-22 07:00"
    assert s["sleep_minutes"] == 493  # 22:47 → 07:00 (8h13m)
    assert s["events"] == [] and s["standby"]["woke_early"] is False
    assert s["standby"]["considered"] == {"thunder_prob": 0.0, "message_prob": 0.0, "insomnia_prob": 0.0}
    assert s["world_update"] == f"你 {start_hm} 躺下睡了，一觉睡到早上 07:00 自然醒。天亮了，新的一天开始了。"
    assert r["world_update"] == s["world_update"]
    assert s["effects"]["in_bed"] is False and s["effects"]["asleep"] is False

    env = c.get("/api/environment")
    assert env["time"]["now"] == "2026-12-22 07:00" and env["time"]["day"] == 2
    assert env["time"]["weekday"] == "周二" and env["time"]["period"] == "早上"
    assert env["dynamic"]["body"]["in_bed"] is False and env["dynamic"]["body"]["asleep"] is False
    assert env["dynamic"]["body"]["awake_reason"] == "morning"
    assert env["sleep"]["brief"] == f"昨夜 {start_hm} 睡下，07:00 自然醒"
    assert env["sleep"]["last"]["awake_reason"] == "morning"
    assert env["sleep"]["last"]["events"] == []
    assert env["sleep"]["last"]["sleep_minutes"] == 493

    # Events: standby_loop executed + maintenance_result; timeline summary.
    evs = c.get("/api/events", params={"thread_id": tid, "topic": "standby_loop", "limit": 10})["events"]
    assert len(evs) == 1
    p = evs[0]["payload"]
    assert p["woke_early"] is False and p["quality"] == "morning"
    assert p["planned_wake_at"] == "2026-12-22 07:00" and p["woke_at"] == "2026-12-22 07:00"
    assert p["events"] == [] and p["sleep_minutes"] == 493
    assert p["considered"]["thunder_prob"] == 0.0
    assert p["behavior"]["day_sleep"] is False
    tl = c.get("/api/timeline", params={"thread_id": tid, "limit": 50})["items"]
    sb = [e for e in tl if e["topic"] == "standby_loop"]
    assert sb and sb[-1]["epistemic"] == "executed"
    assert sb[-1]["summary"].startswith("待机到早上：")

    # Prompt reflects next morning + last night.
    ctx = c.post("/api/context", {"text": "早上好", "thread_id": tid})
    assert "【当前时间】2026-12-22 07:00（周二，早上；第 2 天；北京时间（UTC+08:00））" in ctx["system"]
    assert f"【睡眠】昨夜 {start_hm} 睡下，07:00 自然醒" in ctx["system"]
    assert "【今天】还没做什么特别的事" in ctx["system"]

    # Morning actions work; time continues from 07:00.
    up = _act(c, "起床")
    assert up["ok"] is True and up["unhandled"] is False
    meal = _act(c, "吃个饭")
    assert meal["ok"] is True and meal["environment"]["time"]["time"] == "07:20"


# ---------------------------------------------------------------------------
# 4. Thunder wake — grounded in network-synced weather
# ---------------------------------------------------------------------------

def test_standby_thunder_wake_grounded_in_weather(factory):
    state = WeatherState(code=95, daily_code=95)
    with mock_weather(state) as url:
        env = {
            "GALAXY_WEATHER_ENABLED": "1",
            "GALAXY_WEATHER_URL": url,
            "GALAXY_WEATHER_CITY": "雷城",
            "GALAXY_CLOCK_START": "2026-12-21 23:00",
            "GALAXY_STANDBY_THUNDER_PROB": "1",
            "GALAXY_STANDBY_MESSAGE_PROB": "0",
            "GALAXY_STANDBY_INSOMNIA_PROB": "0",
            "GALAXY_STANDBY_SEED": "7",
        }
        srv = _server(factory, "standby_thunder", env=env)
        c = srv.client
        tid = c.post("/api/threads", {"title": "雷声"})["thread"]["id"]
        assert c.post("/api/weather/refresh", {})["ok"] is True
        _prep_sleep(c)
        envr = c.get("/api/environment")
        assert envr["weather"]["thunder"] is True and envr["weather"]["synced"] is True
        start_time = envr["time"]["now"]  # 23:00 + 17 min prep = 23:17
        assert start_time == "2026-12-21 23:17"
        start_hm = envr["time"]["time"]

        r = c.post("/api/maintenance/act", {"doing": "睡觉", "thread_id": tid})
        assert r["ok"] is True and r["blocked"] is False
        s = r["sleep"]
        assert s["woke_early"] is True and s["quality"] == "thunder" and s["awake_reason"] == "thunder"
        assert s["started_at"] == start_time
        woke = _dt.datetime.fromisoformat(s["woke_at"])
        start = _dt.datetime.fromisoformat(start_time)
        # thunder window: within the first ~3h of standby (ticks 0..12 from 23:11)
        assert _dt.datetime(2026, 12, 21, 23, 32) <= woke <= _dt.datetime(2026, 12, 22, 2, 32), s["woke_at"]
        assert 15 <= (woke - start).total_seconds() / 60 <= 200
        assert s["world_update"].startswith(f"你 {start_hm} 躺下睡了。夜里 {woke.strftime('%H:%M')}，外面的雷一直打，把你吵醒了。")
        assert "窗外一道闪电" in s["world_update"] and "你还在床上，没下床。" in s["world_update"]
        assert len(s["events"]) == 1
        ev = s["events"][0]
        assert ev["type"] == "thunder" and ev["probability"] == 1.0
        assert any("weather=雷阵雨" in x for x in ev["evidence"])
        assert any("thunder=true" in x for x in ev["evidence"])
        assert s["standby"]["considered"]["thunder_prob"] == 1.0
        assert s["effects"]["in_bed"] is True and s["effects"]["asleep"] is False
        assert s["effects"]["wake_reason"] == "thunder"

        envr = c.get("/api/environment")
        assert envr["time"]["now"] == s["woke_at"] and envr["time"]["period"] in ("深夜", "清晨")
        assert envr["time"]["date"] == s["woke_at"][:10]
        assert envr["dynamic"]["body"]["in_bed"] is True
        assert envr["dynamic"]["body"]["asleep"] is False
        assert envr["dynamic"]["body"]["awake_reason"] == "thunder"
        assert envr["sleep"]["brief"].startswith(f"夜里 {start_hm} 睡下，")
        assert "被雷声吵醒" in envr["sleep"]["brief"] and "还躺在床上没起来" in envr["sleep"]["brief"]
        assert envr["sleep"]["last"]["quality"] == "thunder"
        assert envr["sleep"]["last"]["events"][0]["type"] == "thunder"

        # standby_loop event: weather evidence + behavior snapshot.
        evs = c.get("/api/events", params={"thread_id": tid, "topic": "standby_loop", "limit": 10})["events"]
        assert len(evs) == 1
        p = evs[0]["payload"]
        assert p["woke_early"] is True and p["quality"] == "thunder"
        assert p["weather"]["thunder"] is True and p["weather"]["condition"] == "雷阵雨"
        assert p["events"][0]["type"] == "thunder"
        assert p["behavior"]["resleep_after_wake"] is False
        assert p["behavior"]["naps_today"] is False
        tl = c.get("/api/timeline", params={"thread_id": tid, "limit": 50})["items"]
        assert any(e["topic"] == "standby_loop" and e["epistemic"] == "executed" and e["summary"].startswith("待机唤醒：")
                   for e in tl)

        # Prompt: woken in bed; continuity now blocks eating until getting up.
        ctx = c.post("/api/context", {"text": "外面怎么了", "thread_id": tid})
        assert f"【当前时间】{s['woke_at']}" in ctx["system"]
        assert f"【睡眠】夜里 {start_hm} 睡下，" in ctx["system"] and "被雷声吵醒" in ctx["system"]
        assert "现在躺在床上醒着" in ctx["system"]
        assert "床=在床上" in ctx["system"]
        blocked = _act(c, "吃个饭")
        assert blocked["ok"] is False and blocked["blocked"] is True
        assert "还在床上" in blocked["world_update"]
        up = _act(c, "起床")
        assert up["ok"] is True and up["environment"]["dynamic"]["body"]["in_bed"] is False

    # Grounding negative control: clear weather + thunder_prob=1 must NOT wake
    # with thunder (weather is not thunder), it sleeps through to morning.
    clear = WeatherState(code=0, daily_code=0)
    with mock_weather(clear) as url2:
        env2 = {
            "GALAXY_WEATHER_ENABLED": "1",
            "GALAXY_WEATHER_URL": url2,
            "GALAXY_CLOCK_START": "2026-12-21 23:00",
            "GALAXY_STANDBY_THUNDER_PROB": "1",
            "GALAXY_STANDBY_MESSAGE_PROB": "0",
            "GALAXY_STANDBY_INSOMNIA_PROB": "0",
        }
        srv2 = _server(factory, "standby_no_thunder", env=env2)
        c2 = srv2.client
        assert c2.post("/api/weather/refresh", {})["ok"] is True
        assert c2.get("/api/environment")["weather"]["thunder"] is False
        _prep_sleep(c2)
        r2 = c2.post("/api/maintenance/act", {"doing": "睡觉"})
        s2 = r2["sleep"]
        assert s2["quality"] == "morning" and s2["woke_early"] is False and s2["events"] == []
        assert s2["standby"]["considered"]["thunder_prob"] == 0.0
        assert "自然醒" in s2["world_update"]


# ---------------------------------------------------------------------------
# 5. Phone wake — grounded in unanswered phone notifications (content gated)
# ---------------------------------------------------------------------------

def test_standby_phone_wake_grounded_in_notifications(factory):
    env = {
        "GALAXY_CLOCK_START": "2026-12-21 22:40",
        "GALAXY_STANDBY_THUNDER_PROB": "0",
        "GALAXY_STANDBY_MESSAGE_PROB": "1",
        "GALAXY_STANDBY_INSOMNIA_PROB": "0",
        "GALAXY_STANDBY_SEED": "11",
    }
    srv = _server(factory, "standby_phone", env=env)
    c = srv.client
    tid = c.post("/api/threads", {"title": "手机响"})["thread"]["id"]
    q1 = c.post("/api/ingress/qq", {"text": "今晚一起吃饭吗？我在楼下等你", "user_id": "u_ph", "sender": "小林"})
    q2 = c.post("/api/ingress/wechat", {"text": "到家了吗？外面要下雨", "user_id": "u_wx", "sender": "阿青"})
    assert q1["queued"] is True and q2["queued"] is True
    assert c.get("/api/phone")["pending"] == 2
    assert c.get("/api/phone", params={"view": "ai"})["pending"] is None

    _prep_sleep(c)
    r = c.post("/api/maintenance/act", {"doing": "睡觉", "thread_id": tid})
    assert r["ok"] is True and r["blocked"] is False
    s = r["sleep"]
    assert s["woke_early"] is True and s["quality"] == "phone" and s["awake_reason"] == "phone"
    assert s["events"][0]["type"] == "phone" and s["events"][0]["probability"] == 0.95
    assert s["standby"]["considered"]["message_prob"] == 0.95
    woke = _dt.datetime.fromisoformat(s["woke_at"])
    start = _dt.datetime.fromisoformat(s["started_at"])
    assert 15 <= (woke - start).total_seconds() / 60 <= 180
    assert "手机在书桌上一直震、屏幕亮了又亮，把你吵醒了。" in s["world_update"]
    assert "你还没拿手机，看不到是谁发的、有什么消息。" in s["world_update"]
    assert "你还在床上，没下床。" in s["world_update"]
    # Phone gating: the wake description must not leak message content/count.
    for secret in ("今晚一起吃饭", "到家了吗", "小林", "阿青", "2 条", "两条"):
        assert secret not in s["world_update"], secret

    envr = c.get("/api/environment")
    assert envr["dynamic"]["body"]["in_bed"] is True and envr["dynamic"]["body"]["awake_reason"] == "phone"
    assert envr["phone"]["held"] is False and "看不到" in envr["phone"]["screen_text"]
    assert envr["sleep"]["brief"].startswith("夜里 ")
    assert "被手机响吵醒" in envr["sleep"]["brief"]
    ctx = c.post("/api/context", {"text": "什么声音", "thread_id": tid})
    assert "被手机响吵醒" in ctx["system"] and "现在躺在床上醒着" in ctx["system"]
    assert "今晚一起吃饭" not in ctx["system"] and "小林" not in ctx["system"]

    # Next step: 看手机 picks up the phone and reveals the waiting messages.
    look = _act(c, "看手机")
    assert look["ok"] is True and look["blocked"] is False
    envr = c.get("/api/environment")
    assert envr["phone"]["held"] is True and envr["phone"]["screen"] == "chat"
    lines = " ".join(envr["phone"]["screen_lines"])
    assert "今晚一起吃饭" in lines and "到家了吗" in lines
    assert "2 条待处理" in envr["phone"]["screen_text"]

    # Grounding negative control: no waiting notifications + prob=1 → no phone wake.
    srv2 = _server(
        factory,
        "standby_no_phone",
        env={
            "GALAXY_CLOCK_START": "2026-12-21 22:40",
            "GALAXY_STANDBY_THUNDER_PROB": "0",
            "GALAXY_STANDBY_MESSAGE_PROB": "1",
            "GALAXY_STANDBY_INSOMNIA_PROB": "0",
        },
    )
    c2 = srv2.client
    _prep_sleep(c2)
    r2 = c2.post("/api/maintenance/act", {"doing": "睡觉"})
    s2 = r2["sleep"]
    assert s2["quality"] == "morning" and s2["events"] == []
    assert s2["standby"]["considered"]["message_prob"] == 0.0
    assert "手机" not in s2["world_update"]


# ---------------------------------------------------------------------------
# 6. Insomnia — grounded in today's behavior + re-sleep after a night wake
# ---------------------------------------------------------------------------

def test_standby_insomnia_grounded_in_today_behavior(factory):
    env = {
        "GALAXY_CLOCK_START": "2026-12-21 14:00",
        "GALAXY_STANDBY_THUNDER_PROB": "0",
        "GALAXY_STANDBY_MESSAGE_PROB": "0",
        "GALAXY_STANDBY_INSOMNIA_PROB": "0.2",
        "GALAXY_STANDBY_SEED": "3",
    }
    srv = _server(factory, "standby_insomnia", env=env)
    c = srv.client
    tid = c.post("/api/threads", {"title": "失眠"})["thread"]["id"]

    # Today's behavior: daytime nap + late-night phone use.
    nap_rest = _act(c, "休息")
    assert nap_rest["ok"] is True
    # 休息 = move_to bedroom (2 min) + rest (30 min) → 14:32
    assert c.get("/api/environment")["time"]["time"] == "14:32"
    assert c.get("/api/environment")["today"]["counts"]["naps"] == 1
    assert _act(c, "起床")["ok"] is True
    c.post("/api/maintenance/time", {"set": "2026-12-21 22:20"})
    assert _act(c, "看手机")["ok"] is True
    assert _act(c, "放下手机")["ok"] is True
    day = c.get("/api/environment")["today"]
    assert day["counts"]["naps"] == 1 and day["counts"]["late_phone"] == 1
    assert day["counts"]["phone_uses"] == 1
    _prep_sleep(c)
    envr = c.get("/api/environment")
    assert envr["time"]["date"] == "2026-12-21" and envr["time"]["hour"] == 22

    r = c.post("/api/maintenance/act", {"doing": "睡觉", "thread_id": tid})
    assert r["ok"] is True and r["blocked"] is False
    s = r["sleep"]
    # base 0.2 + 0.14*1 nap + 0.08*1 late_phone = 0.42
    considered = s["standby"]["considered"]
    assert considered["thunder_prob"] == 0.0 and considered["message_prob"] == 0.0
    assert abs(considered["insomnia_prob"] - 0.42) < 1e-9, considered
    if s["quality"] == "insomnia":
        assert s["woke_early"] is True and s["awake_reason"] == "insomnia"
        assert "翻来覆去、越想睡越睡不着——失眠了，还醒着躺在床上。" in s["world_update"]
        ev = s["events"][0]
        assert ev["type"] == "insomnia" and ev["probability"] == 0.42
        assert any("今天白天休息过" in x for x in ev["evidence"])
        assert any("今天深夜用过手机" in x for x in ev["evidence"])
        woke = _dt.datetime.fromisoformat(s["woke_at"])
        start = _dt.datetime.fromisoformat(s["started_at"])
        assert 15 <= (woke - start).total_seconds() / 60 <= 100
        envr = c.get("/api/environment")
        assert envr["dynamic"]["body"]["in_bed"] is True
        assert envr["dynamic"]["body"]["awake_reason"] == "insomnia"
        assert envr["sleep"]["brief"] == "夜里 22:37 躺下，23:22 还醒着（失眠）" or "失眠" in envr["sleep"]["brief"]
        # Re-sleep while still in bed: resleep modifier (+0.20) applies and is recorded.
        if envr["time"]["date"] == "2026-12-21":
            r2 = c.post("/api/maintenance/act", {"doing": "睡觉"})
            s2 = r2["sleep"]
            assert s2["standby"]["behavior"]["resleep_after_wake"] is True
            # 0.2 + 0.14 + 0.08 + 0.20 = 0.62
            assert abs(s2["standby"]["considered"]["insomnia_prob"] - 0.62) < 1e-9, s2["standby"]["considered"]
    else:
        # With the configured seed the roll should trigger insomnia; if the RNG
        # sequence changes, keep the grounding assertions strict instead of
        # silently passing: fail loudly so the seed is re-picked.
        raise AssertionError(f"seed 3 did not trigger insomnia (quality={s['quality']}, prob=0.42)")


# ---------------------------------------------------------------------------
# 7. Daytime nap: no night events; probabilistic seeded mix at night
# ---------------------------------------------------------------------------

def test_daytime_sleep_is_a_quiet_nap_and_night_is_probabilistic(factory):
    state = WeatherState(code=95, daily_code=95)
    with mock_weather(state) as url:
        env = {
            "GALAXY_WEATHER_ENABLED": "1",
            "GALAXY_WEATHER_URL": url,
            "GALAXY_CLOCK_START": "2026-12-21 14:00",
            "GALAXY_STANDBY_THUNDER_PROB": "1",
            "GALAXY_STANDBY_MESSAGE_PROB": "1",
            "GALAXY_STANDBY_INSOMNIA_PROB": "1",
            "GALAXY_STANDBY_SEED": "42",
        }
        srv = _server(factory, "standby_nap", env=env)
        c = srv.client
        assert c.post("/api/weather/refresh", {})["ok"] is True
        _prep_sleep(c)  # 14:00 + 17 min = 14:17
        envr = c.get("/api/environment")
        assert envr["time"]["now"] == "2026-12-21 14:17"
        r = c.post("/api/maintenance/act", {"doing": "睡觉"})
        s = r["sleep"]
        assert s["quality"] == "nap" and s["awake_reason"] == "nap" and s["woke_early"] is False
        assert s["events"] == [] and s["standby"]["considered"] == {
            "thunder_prob": 0.0, "message_prob": 0.0, "insomnia_prob": 0.0}
        assert s["world_update"] == "你 14:17 躺下睡了个午觉，16:17 自然醒了。"
        assert s["sleep_minutes"] == 120
        envr = c.get("/api/environment")
        assert envr["time"]["now"] == "2026-12-21 16:17" and envr["time"]["day"] == 1
        assert envr["dynamic"]["body"]["in_bed"] is False
        assert envr["sleep"]["brief"] == "白天 14:17 小睡了一会儿，16:17 醒"

    # Seeded probabilistic night: thunder weather + default probs, no messages.
    state2 = WeatherState(code=95, daily_code=95)
    with mock_weather(state2) as url2:
        env2 = {
            "GALAXY_WEATHER_ENABLED": "1",
            "GALAXY_WEATHER_URL": url2,
            "GALAXY_CLOCK_START": "2026-12-21 22:30",
            "GALAXY_STANDBY_THUNDER_PROB": "0.8",
            "GALAXY_STANDBY_MESSAGE_PROB": "0.6",
            "GALAXY_STANDBY_INSOMNIA_PROB": "0.12",
            "GALAXY_STANDBY_SEED": "42",
        }
        srv2 = _server(factory, "standby_mix", env=env2)
        c2 = srv2.client
        assert c2.post("/api/weather/refresh", {})["ok"] is True
        qualities = []
        for _ in range(10):
            c2.post("/api/maintenance/time", {"set": "2026-12-21 22:30"})
            # Reset body to a coherent ready-to-sleep state on repeated cycles.
            envr = c2.get("/api/environment")
            if envr["dynamic"]["body"]["in_bed"] or envr["position"]["location"] != "bedroom":
                _act(c2, "起床")
                _prep_sleep(c2)
            r = c2.post("/api/maintenance/act", {"doing": "睡觉"})
            assert r["ok"] is True and r["blocked"] is False, r
            s = r["sleep"]
            assert s["standby"]["considered"]["message_prob"] == 0.0, "no messages → zero phone-wake probability"
            assert s["standby"]["considered"]["thunder_prob"] == 0.8
            if s["woke_early"]:
                assert s["events"] and s["events"][0]["type"] in ("thunder", "insomnia")
                if s["events"][0]["type"] == "thunder":
                    assert s["events"][0]["probability"] == 0.8
            else:
                assert s["quality"] == "morning" and s["events"] == []
            qualities.append(s["quality"])

        # Same seed → deterministic mix; both outcomes occur across 10 nights
        # (probabilistic, not all-or-nothing).
        assert "thunder" in qualities, qualities
        assert "morning" in qualities, qualities
        assert "phone" not in qualities, qualities
        assert set(qualities) <= {"thunder", "morning", "insomnia"}, qualities
        # At least one early wake and one natural morning.
        assert qualities.count("morning") >= 1 and sum(1 for q in qualities if q != "morning") >= 1
