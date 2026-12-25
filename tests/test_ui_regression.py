"""Deterministic real-browser regression for the standalone Web UI.

Runs headless Chromium (Playwright) against the real Hub binary with a mock
consciousness script, so the layered world/UI contract is checked end-to-end:
world-page surroundings card (time/weather/sleep/today + refresh weather button),
layered chat receipt (想/做/时间与天气/世界变化/维护层拦截/睡眠待机/夜间事件),
blocked action scene description, and the second-turn noop + surroundings update.

Skips cleanly when Playwright or a Chromium build is unavailable.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from galaxy_test_servers import ServerFactory, find_free_port, write_mock_script

try:  # optional test dependency
    from playwright.sync_api import sync_playwright
except Exception:  # pragma: no cover - environment without playwright
    sync_playwright = None


THUNDER = {
    "current": {
        "time": "2026-12-21T22:00", "temperature_2m": -1.0, "apparent_temperature": -4.2,
        "relative_humidity_2m": 82, "precipitation": 3.4, "weather_code": 95, "wind_speed_10m": 12.0,
    },
    "daily": {
        "weather_code": [95], "temperature_2m_max": [1.0], "temperature_2m_min": [-4.0],
        "precipitation_probability_max": [90],
    },
    "timezone": "Asia/Shanghai",
}


class WeatherMock:
    def __init__(self):
        outer = self
        self.requests: list[str] = []
        self.port = find_free_port()
        self.url = f"http://127.0.0.1:{self.port}/v1/forecast"

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                outer.requests.append(self.path)
                body = json.dumps(THUNDER, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        try:
            self.httpd.shutdown()
            self.httpd.server_close()
        except Exception:
            pass


@pytest.fixture(scope="module")
def factory():
    f = ServerFactory()
    try:
        yield f
    finally:
        f.close()


@pytest.fixture(scope="module")
def browser():
    if sync_playwright is None:
        pytest.skip("playwright is not installed")
    pw = None
    b = None
    try:
        pw = sync_playwright().start()
        b = pw.chromium.launch(headless=True)
    except Exception as exc:  # pragma: no cover - environment without chromium
        if pw is not None:
            try:
                pw.stop()
            except Exception:
                pass
        pytest.skip(f"chromium unavailable: {exc}")
    try:
        yield b
    finally:
        try:
            b.close()
        finally:
            pw.stop()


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


def _wait_text(page, selector: str, needle: str, timeout: int = 25000):
    page.wait_for_function(
        "([sel, text]) => { const el = document.querySelector(sel); return !!el && el.innerText.includes(text); }",
        arg=[selector, needle], timeout=timeout)


def _text(page, selector: str) -> str:
    return page.inner_text(selector)


def test_ui_layered_chat_env_card_and_blocked_scene_description(factory, browser, tmp_path):
    script = [
        {"thought": "看下手机", "doing": "看手机", "speech": "我先看下手机。"},
        {"thought": "该睡了", "doing": "睡觉", "speech": "晚安。"},
    ]
    pth = write_mock_script(tmp_path / "ui_basic.json", script)
    srv = factory(name="ui_basic", env=_env(GALAXY_MOCK_SCRIPT=str(pth)))
    base = f"http://127.0.0.1:{srv.port}"
    page = browser.new_page(viewport={"width": 1320, "height": 940})
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.set_default_timeout(20000)
    try:
        page.goto(base + "/", wait_until="networkidle")

        # World page: surroundings card (initial morning state, weather disabled).
        page.click('a[data-view="world"]')
        _wait_text(page, "#env-root", "周围环境（维护层）")
        _wait_text(page, "#env-root", "今日天气：天气同步已关闭")
        envtxt = _text(page, "#env-root")
        for needle in (
            "当前时间：2026-12-21 22:30（周一，晚上；第 1 天）",
            "今日天气：天气同步已关闭",
            "睡眠：还没睡过",
            "今天：还没做什么特别的事",
            "时间 2026-12-21 22:30",
            "天气 未启用",
            "睡眠 醒着",
            "床: 不在床上",
        ):
            assert needle in envtxt, (needle, envtxt[:600])

        # Layered chat turn 1: 看手机 → receipt (想/做/时间/世界变化/维护层执行) + env update.
        page.click('a[data-view="chat"]')
        page.wait_for_selector("#chat-text", state="visible")
        page.check("#chat-layered")
        page.fill("#chat-text", "看下手机")
        page.click("#chat-send-btn")
        _wait_text(page, "#chat-receipt", "分层意识 / 维护层", timeout=30000)
        _wait_text(page, "#chat-receipt", "维护层执行：take_phone、phone_look、use_phone")
        rc = _text(page, "#chat-receipt")
        for needle in (
            "想", "看下手机",
            "做", "看手机",
            "时间 2026-12-21 22:35（晚上） · 天气 天气同步已关闭",
            "世界变化", "手机屏幕：主屏；没有新消息。",
            "周围环境：家·房间；2026-12-21 22:35（晚上）；天气未启用；手机：主屏",
        ):
            assert needle in rc, (needle, rc[:600])
        assert "维护层拦截" not in rc
        assert "想" in rc and "做" in rc
        msgs = _text(page, "#chat-messages")
        assert "手机屏幕：主屏；没有新消息。" in msgs

        # World page reflects the phone in hand / main screen.
        page.click('a[data-view="world"]')
        _wait_text(page, "#env-root", "手机 在手上")
        _wait_text(page, "#env-root", "屏幕 主屏")
        envtxt = _text(page, "#env-root")
        assert "手里: phone" in envtxt and "位置 房间" in envtxt

        # Layered chat turn 2: 睡觉 at room → blocked with scene description, env unchanged.
        page.click('a[data-view="chat"]')
        page.fill("#chat-text", "我睡了")
        page.click("#chat-send-btn")
        _wait_text(page, "#chat-receipt", "维护层拦截", timeout=30000)
        _wait_text(page, "#chat-receipt", "缺少步骤：洗脸、刷牙、走到卧室床边")
        rc = _text(page, "#chat-receipt")
        assert "环境未改变" in rc
        assert "不能直接躺下睡觉" in rc
        assert "周围环境：家·房间；2026-12-21 22:35（晚上）" in rc
        msgs = _text(page, "#chat-messages")
        assert "你行动的过程中突然发现自己还没洗脸刷牙、走进卧室" in msgs
        assert "不能直接躺下睡觉" in msgs

        # Env still room / time unchanged after blocked turn.
        page.click('a[data-view="world"]')
        _wait_text(page, "#env-root", "位置 房间")
        envtxt = _text(page, "#env-root")
        assert "当前时间：2026-12-21 22:35（周一，晚上；第 1 天）" in envtxt
        assert "床: 不在床上" in envtxt and "手机 在手上" in envtxt
        assert not errors, errors
    finally:
        page.close()
        srv.stop()


def test_ui_standby_thunder_wake_weather_refresh_and_wake_turn(factory, browser, tmp_path):
    mock = WeatherMock()
    script = [
        {"thought": "困了，先睡吧", "doing": "睡觉", "speech": "晚安。"},
        {"thought": "刚才被雷吵醒了", "doing": "继续躺在床上", "speech": "刚才被雷声吵醒了，现在 23:32。"},
    ]
    pth = write_mock_script(tmp_path / "ui_standby.json", script)
    srv = factory(name="ui_standby", env=_env(
        GALAXY_MOCK_SCRIPT=str(pth),
        GALAXY_WEATHER_ENABLED="1",
        GALAXY_WEATHER_URL=mock.url,
        GALAXY_WEATHER_CITY="测试城",
        GALAXY_WEATHER_TIMEOUT="3",
        GALAXY_STANDBY_THUNDER_PROB="1",
        GALAXY_STANDBY_SEED="7",
    ))
    base = f"http://127.0.0.1:{srv.port}"
    c = srv.client
    page = browser.new_page(viewport={"width": 1320, "height": 940})
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.set_default_timeout(20000)
    try:
        # Coherent bedtime prep through the maintenance layer (22:30 + 17 = 22:47).
        for doing in ("换鞋", "洗脸", "刷牙", "去卧室"):
            r = c.post("/api/maintenance/act", {"doing": doing})
            assert r["ok"] is True and r["blocked"] is False, (doing, r)

        page.goto(base + "/", wait_until="networkidle")
        page.click('a[data-view="world"]')
        _wait_text(page, "#env-root", "今日天气：测试城：雷阵雨")
        envtxt = _text(page, "#env-root")
        assert "当前时间：2026-12-21 22:47" in envtxt and "睡眠：还没睡过" in envtxt
        assert "今天：洗漱 2 次、换鞋 1 次、走动 4 次" in envtxt

        # Refresh-weather button: POST /api/weather/refresh → toast + second request.
        before = len(mock.requests)
        page.click('button[data-act="env-weather-refresh"]')
        _wait_text(page, "#toasts", "天气已同步")
        # wait until the mock saw the refresh request
        deadline = 50
        while len(mock.requests) <= before and deadline > 0:
            page.wait_for_timeout(200)
            deadline -= 1
        assert len(mock.requests) >= before + 1, (before, len(mock.requests))
        toast = _text(page, "#toasts")
        assert "测试城：雷阵雨" in toast and "有雷电" in toast

        # Layered chat: 睡觉 → standby loop wakes early on thunder at 23:32.
        page.click('a[data-view="chat"]')
        page.wait_for_selector("#chat-text", state="visible")
        page.check("#chat-layered")
        page.fill("#chat-text", "我困了，直接睡觉吧")
        page.click("#chat-send-btn")
        _wait_text(page, "#chat-receipt", "睡眠待机", timeout=35000)
        _wait_text(page, "#chat-receipt", "夜间事件：thunder(1)")
        rc = _text(page, "#chat-receipt")
        for needle in (
            "分层意识 / 维护层",
            "时间 2026-12-21 23:32（深夜） · 天气 测试城：雷阵雨",
            "睡眠待机 2026-12-21 22:47 → 2026-12-21 23:32（被雷声吵醒，提前醒来，还在床上；睡了 45 分钟）",
            "夜间事件：thunder(1)",
            "世界变化", "外面的雷一直打，把你吵醒了",
            "维护层执行：sleep",
            "周围环境：家·卧室；2026-12-21 23:32（深夜）；测试城 雷阵雨；",
        ):
            assert needle in rc, (needle, rc[:800])
        assert "维护层拦截" not in rc

        # World page after the wake: surroundings card shows the wake record.
        page.click('a[data-view="world"]')
        _wait_text(page, "#env-root", "当前时间：2026-12-21 23:32")
        _wait_text(page, "#env-root", "睡眠：夜里 22:47 睡下，23:32 被雷声吵醒")
        envtxt = _text(page, "#env-root")
        assert "时间 2026-12-21 23:32" in envtxt and "睡眠 在床上" in envtxt
        assert "床: 在床上" in envtxt and "位置 卧室" in envtxt
        assert "天气 测试城 雷阵雨 -1℃" in envtxt

        # Second turn: "刚才怎么了？现在几点了？" → noop doing, no blocked/wake receipt,
        # reply reflects the wake state (reads 时间/天气/睡眠 from surroundings).
        page.click('a[data-view="chat"]')
        page.fill("#chat-text", "刚才怎么了？现在几点了？")
        page.click("#chat-send-btn")
        _wait_text(page, "#chat-receipt", "维护层执行：无环境动作（noop）", timeout=30000)
        _wait_text(page, "#chat-messages", "刚才被雷声吵醒了，现在 23:32。")
        rc2 = _text(page, "#chat-receipt")
        assert "睡眠待机" not in rc2  # this turn did not run the standby loop; sleep is the view
        assert "世界变化" in rc2 and "你正躺在床上，没有起身。" in rc2
        assert "时间 2026-12-21 23:32（深夜）" in rc2
        msgs = _text(page, "#chat-messages")
        assert "维护层结果" in msgs and "维护层：你正躺在床上，没有起身。" in msgs
        assert "维护动作 noop · executed：你正躺在床上，没有起身。" in msgs

        page.click('a[data-view="world"]')
        _wait_text(page, "#env-root", "当前时间：2026-12-21 23:32")
        envtxt = _text(page, "#env-root")
        assert "睡眠 在床上" in envtxt and "床: 在床上" in envtxt
        assert "今天：洗漱 2 次、换鞋 1 次、走动 4 次" in envtxt
        assert not errors, errors
    finally:
        page.close()
        srv.stop()
        mock.close()
