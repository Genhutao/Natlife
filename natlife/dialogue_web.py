"""Local N1 chat. The clock supplies ticks. The model chooses the next action or quiet."""

import argparse
import asyncio
import time
from contextlib import asynccontextmanager, suppress
from datetime import date, timedelta
from typing import Literal

import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .concept_train import ROOT, tokenizer, tokens
from .neural_dialogue import Conversation, NeuralDialogue
from .online_correction import OPTIONS
from .timeline import symbols

HOST = "127.0.0.1"
PORT = 18087
TTL = 1800
CAPACITY = 12


class Event(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)
    action: Literal[
        "say", "advance", "reset", "auto", "tick", "feedback", "undo", "exercise", "stop", "calibrate"
    ]
    text: str = Field(default="", max_length=94)
    days: int = Field(default=0, ge=0, le=365)
    enabled: bool | None = None
    intent: str = ""
    exercise: str = ""
    calibration: dict[str, list[float | int]] | None = Field(default=None, max_length=8)
    turn: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def check(self):
        if bool(self.text) != (self.action == "say") or (self.action == "advance") != bool(self.days):
            raise ValueError("input does not match action")
        if (self.enabled is not None) != (self.action == "auto"):
            raise ValueError("auto setting missing or unexpected")
        if (self.action == "exercise") != bool(self.exercise):
            raise ValueError("exercise id missing or unexpected")
        if (self.action == "calibrate") != (self.calibration is not None):
            raise ValueError("calibration missing or unexpected")
        if self.action == "feedback":
            if self.intent not in OPTIONS:
                raise ValueError("unknown intent")
        elif self.intent:
            raise ValueError("feedback not expected")
        if (self.action in ("feedback", "undo")) != bool(self.turn):
            raise ValueError("invalid feedback turn")
        if len(list(symbols(self.text))) > 94:
            raise ValueError("too many symbols")
        return self


def infer(c, text, day):
    try:
        branch = c.branch()
        result = branch.step(text, day)
        return branch, result
    finally:
        tokens.cache_clear()
        tokenizer()._chunk_cache.clear()


def create_app(
    port=PORT,
    version="n1_resonance",
    delay=18.0,
    next_delay=9.0,
    associative=False,
    proactive=False,
    turn_taking=False,
    floor_name="n1_dialogic",
    facts=None,
    theatre=None,
    afterthought=False,
):
    if afterthought and theatre not in ("n1_viewpoint", "n1_nuance", "n1_discourse", "n1_shared"):
        raise ValueError("afterthought requires learned cast memory")
    if (turn_taking or facts or theatre) and not proactive:
        raise ValueError("turn-taking, fact reading and theatre require proactive dialogue")
    authority = f"{HOST}:{port}"

    @asynccontextmanager
    async def lifespan(app):
        app.state.network = (
            NeuralDialogue.load(version, associative=True)
            if associative
            else NeuralDialogue.load(version)
        )
        if proactive:
            from .initiative_runtime import InitiativeSystem

            app.state.network = InitiativeSystem.load(app.state.network, devices=True)
            if turn_taking:
                from .turntaking import load_floor

                app.state.network.floor = load_floor(floor_name)
            if theatre:
                from .theatre_model import Theatre

                app.state.network.theatre = Theatre.load(theatre)
                if afterthought:
                    from .afterthought import Continuation

                    app.state.network.continuation = Continuation.load(
                        app.state.network.theatre.memory.binding
                    )
            if facts:
                from .reader import load_reader

                app.state.network.reader = load_reader(facts)
        app.state.lock = asyncio.Lock()
        app.state.connections = 0
        yield
        app.state.network = None

    app = FastAPI(lifespan=lifespan, docs_url=None, openapi_url=None, redoc_url=None)

    def conversation():
        if proactive:
            from .initiative_runtime import InitiatedConversation

            return InitiatedConversation(app.state.network)
        return Conversation(app.state.network)

    def next_tick(output):
        if not proactive:
            if output["move"] == "wait":
                return None
            return time.monotonic() + (next_delay if output["tick"] else delay)
        if output["pending_work"]:
            return time.monotonic() + min(delay, 2.25)
        interval = {
            "soon": min(delay, 2.75),
            "normal": min(delay, 5.5),
            "later": min(delay, 10.5),
            "rest": max(delay, 45),
        }
        # A distinct focus policy may still be active after the general controller rests.
        # Wake it for a decision. This never forces a message.
        seconds = interval[output["pace"]]
        if output.get("pending_focus"):
            seconds = min(seconds, interval["normal"])
        return time.monotonic() + seconds

    @app.get("/")
    def home():
        return HTMLResponse(
            (ROOT / "dialogue_web.html").read_text(encoding="utf8"),
            headers={
                "Cache-Control": "no-store",
                "Referrer-Policy": "no-referrer",
                "X-Content-Type-Options": "nosniff",
                "Content-Security-Policy": f"default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src ws://{authority}; img-src data:; base-uri 'none'; frame-ancestors 'none'; form-action 'none'",
            },
        )

    @app.websocket("/session")
    async def session(ws: WebSocket):
        if ws.headers.get("host") != authority or ws.headers.get("origin") != "http://" + authority:
            await ws.close(code=1008)
            return
        if app.state.connections >= CAPACITY:
            await ws.close(code=1013)
            return
        await ws.accept()
        app.state.connections += 1
        inbox = asyncio.Queue(maxsize=12)
        pending = 0

        async def listen():
            nonlocal pending
            try:
                while True:
                    packet = await ws.receive_text()
                    try:
                        item = Event.model_validate_json(packet)
                    except ValidationError:
                        item = None
                    pending += 1
                    await inbox.put(item)
            except (WebSocketDisconnect, RuntimeError, KeyError):
                pending += 1
                await inbox.put(False)

        reader = asyncio.create_task(listen())
        auto = True
        day = date.today()
        c = conversation()
        deadline = None
        last_user = time.monotonic()
        exercises = {}
        if proactive:
            from .interactive_task import CASES, DeviceEpisode

            exercises = CASES
        try:
            await ws.send_json(
                dict(
                    type="ready",
                    version=version,
                    associative=associative,
                    proactive=proactive,
                    turn_taking=turn_taking,
                    facts=facts,
                    theatre=theatre,
                    afterthought=afterthought,
                    exercises=exercises,
                    auto=auto,
                    day=str(day),
                    idle_seconds=delay,
                    options=OPTIONS,
                )
            )
            while True:
                now = time.monotonic()
                expiry = last_user + TTL
                if now >= expiry:
                    await ws.close(code=1001)
                    return
                timer = min(deadline, expiry) if deadline is not None else expiry
                background = False
                try:
                    item = await asyncio.wait_for(inbox.get(), timeout=max(0.001, timer - now))
                except TimeoutError:
                    if time.monotonic() >= expiry:
                        continue
                    item = Event(action="tick")
                    background = True
                if item is False:
                    return
                if item is None:
                    await ws.send_json(
                        dict(
                            type="error",
                            message="这条输入无法处理。请分成更短的句子，每次不超过 94 个编码符号。",
                        )
                    )
                    continue
                if not background:
                    last_user = time.monotonic()
                if item.action == "reset":
                    c = conversation()
                    day = date.today()
                    deadline = None
                    await ws.send_json(dict(type="reset", day=str(day), auto=auto))
                    continue
                if item.action == "calibrate":
                    if not proactive or c.simulation is not None:
                        await ws.send_json(dict(type="error", message="请在模拟结束后再切换设备经验。"))
                        continue
                    from .gauge_memory import GaugeMemory

                    try:
                        c.gauges = GaugeMemory.restore(item.calibration)
                    except ValueError:
                        await ws.send_json(dict(type="error", message="设备经验格式不正确，未加载。"))
                        continue
                    c.undo = c.latest = None
                    await ws.send_json(dict(type="calibration", calibration=c.gauges.snapshot()))
                    continue
                if item.action in ("exercise", "stop"):
                    if not proactive or (item.action == "exercise" and item.exercise not in exercises):
                        await ws.send_json(dict(type="error", message="当前会话没有这个模拟任务。"))
                        continue
                    c.simulation = DeviceEpisode(item.exercise) if item.action == "exercise" else None
                    c.latest = c.undo = None
                    c.clear_plan()
                    deadline = time.monotonic() + min(delay, 1.0) if auto and c.simulation else None
                    await ws.send_json(
                        dict(type="exercise", case=item.exercise, active=c.simulation is not None)
                    )
                    continue
                if item.action == "auto":
                    auto = item.enabled
                    deadline = (
                        time.monotonic() + delay
                        if auto and (c.turn or getattr(c, "simulation", None))
                        else None
                    )
                    await ws.send_json(dict(type="auto", auto=auto))
                    continue
                if item.action in ("feedback", "undo"):
                    try:
                        if item.action == "feedback":
                            async with app.state.lock:
                                candidate, output = await run_in_threadpool(
                                    c.correct, item.turn, item.intent
                                )
                            c = candidate
                            await ws.send_json(dict(type="step", input="", day=str(day), **output))
                        else:
                            c = c.rollback(item.turn)
                            await ws.send_json(
                                dict(type="undo", turn=c.turn, adapted=c.adaptation.parameters)
                            )
                        deadline = None
                    except ValueError:
                        await ws.send_json(
                            dict(type="error", message="当前轮次已变化，请针对最新一条消息反馈。")
                        )
                    continue
                if item.action == "advance":
                    if item.days > (date.max - day).days:
                        await ws.send_json(dict(type="error", message="日期超出可用范围。"))
                        continue
                    day += timedelta(days=item.days)
                    if proactive:
                        c.clear_plan(new_day=True)
                    c.latest = c.undo = None
                    deadline = None
                    await ws.send_json(dict(type="day", day=str(day), days=item.days))
                    continue
                if item.action == "tick" and not c.turn and not getattr(c, "simulation", None):
                    deadline = None
                    await ws.send_json(dict(type="error", message="先说一句话，再观察空闲动作。"))
                    continue
                snapshot = pending
                await ws.send_json(dict(type="activity", idle=item.action == "tick"))
                try:
                    async with app.state.lock:
                        if background and (snapshot != pending or not inbox.empty()):
                            continue
                        branch, output = await run_in_threadpool(infer, c, item.text or None, day)
                except (ValueError, OverflowError):
                    deadline = None
                    await ws.send_json(
                        dict(type="error", message="这句超出当前模型可处理的范围。请分成短句再试。")
                    )
                    continue
                # An external action arriving during a background read invalidates the speculative snapshot.
                if background and (snapshot != pending or not inbox.empty()):
                    continue
                c = branch
                await ws.send_json(dict(type="step", input=item.text, day=str(day), **output))
                deadline = next_tick(output) if auto and (c.turn or output.get("pending_work")) else None
        except WebSocketDisconnect:
            pass
        finally:
            reader.cancel()
            with suppress(asyncio.CancelledError):
                await reader
            app.state.connections -= 1

    return app


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--associative", action="store_true")
    parser.add_argument("--proactive", action="store_true")
    parser.add_argument("--turn-taking", action="store_true")
    parser.add_argument(
        "--floor-name",
        choices=("n1_turns", "n1_interval", "n1_handoff", "n1_dialogic"),
        default="n1_dialogic",
    )
    parser.add_argument(
        "--theatre",
        choices=(
            "n1_stage",
            "n1_perform",
            "n1_cast",
            "n1_props",
            "n1_viewpoint",
            "n1_nuance",
            "n1_discourse",
            "n1_shared",
        ),
    )
    parser.add_argument(
        "--facts", choices=("n1_facts", "n1_cues", "n1_reading", "n1_paths", "n1_trails")
    )
    parser.add_argument("--afterthought", action="store_true")
    parser.add_argument(
        "--version",
        choices=[
            "n1_perception",
            "n1_expressive",
            "n1_resonance",
            "n1_attuned",
            "n1_coherence",
            "n1_speaker",
            "n1_attentive",
        ],
        default="n1_resonance",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    uvicorn.run(
        create_app(
            args.port,
            args.version,
            associative=args.associative,
            proactive=args.proactive,
            turn_taking=args.turn_taking,
            floor_name=args.floor_name,
            facts=args.facts,
            theatre=args.theatre,
            afterthought=args.afterthought,
        ),
        host=HOST,
        port=args.port,
        access_log=False,
        proxy_headers=False,
        ws_max_size=4096,
        ws_max_queue=16,
    )
