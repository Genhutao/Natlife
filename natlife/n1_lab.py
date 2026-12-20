"""Local N1 experiments. Start from the repository root with python -m natlife.n1_lab."""

import argparse
import asyncio
import secrets
import time
from contextlib import asynccontextmanager, suppress
from copy import copy
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Literal

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .concept_session import Session, load
from .concept_train import ROOT, tokenizer, tokens
from .timeline import CONFIG, symbols
from .trace_memory import Timeline, load_timeline
from .utterance import load_decoder, speak

HOST = "127.0.0.1"
PORT = 18084
URL = f"http://{HOST}:{PORT}"
MAX_BODY = 4096
MAX_TEXT = CONFIG.max_seq_len - 2  # BOS and EOS in timeline.batch_text
CAPACITY = 256
MAX_TABS = 16  # Current models hold <1.8 MiB of tensor data per full tab.
TTL = 30 * 60


class Action(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    action: Literal["start", "close", "record", "concept", "recall", "idle", "advance"]
    session: str = Field(default="", max_length=64)
    version: int = Field(default=0, ge=0)
    text: str = ""
    days: int = 0


@dataclass
class Tab:
    concept: Session
    timeline: Timeline
    day: date
    touched: float
    version: int = 0

    def record(self, text):
        # Both native writes allocate new tensors. Commit only after both succeed.
        concept, timeline = copy(self.concept), copy(self.timeline)
        concept.record(text)
        timeline.record(text, self.day)
        self.concept, self.timeline = concept, timeline

    def ask(self, decoder, question):
        voice = speak(decoder, self.concept, question)
        diag = self.concept.predict(question)
        weight = diag["experts"]["revision_weight"]
        peaks = [diag[k] for k in ("first", "second", "third") if diag.get(k) is not None]
        return dict(
            text=voice["text"],
            ended=voice["ended"],
            focus=diag["focus"],
            sources=list(dict.fromkeys(peaks)),
            experts={"context": 1 - weight, "revision": weight},
        )


class Lab:
    """One set of checkpoints per process. The app serializes all access."""

    def __init__(self):
        base = ROOT / "adapters" / "n1_mixture.pt"
        self.mixture = load(base)
        self.decoder = load_decoder(base.with_name("n1_voice.pt"), base)
        self.calendar = load_timeline("n1_contrast")
        tokenizer()
        self.tabs: dict[str, Tab] = {}

    def reap(self):
        now = time.monotonic()
        for key in list(self.tabs):
            if now - self.tabs[key].touched >= TTL:
                del self.tabs[key]

    def check_text(self, a):
        if a.action not in ("record", "concept", "recall"):
            if a.text:
                raise HTTPException(422, "这个操作不接收文字。")
            return
        if not a.text:
            raise HTTPException(422, "请先输入一句话。")
        if len(a.text) > MAX_TEXT:
            raise HTTPException(422, f"每次最多输入 {MAX_TEXT} 个字符，请拆成短句。")
        if a.action != "recall":
            limit = self.mixture.config.max_seq_len
            if not 0 < len(tokens(a.text)) <= limit:
                raise HTTPException(422, f"概念模型每次支持 1 至 {limit} 个词元，请缩短输入。")
        if a.action != "concept" and len(list(symbols(a.text))) > MAX_TEXT:
            raise HTTPException(422, f"日历最多支持 {MAX_TEXT} 个编码符号，部分字符占多个位置。")

    @torch.inference_mode()
    def execute(self, a: Action):
        try:
            return self._execute(a)
        finally:
            # The training helpers cache input strings and raw UTF-8 chunks globally.
            tokens.cache_clear()
            tokenizer()._chunk_cache.clear()

    def _execute(self, a):
        self.reap()
        self.check_text(a)
        if a.action != "advance" and a.days:
            raise HTTPException(422, "只有推进时间时可以填写天数。")
        key = a.session
        if a.action == "close":
            self.tabs.pop(key, None)
            return {"closed": True}
        if a.action == "start":
            self.tabs.pop(key, None)
            if len(self.tabs) >= MAX_TABS:
                raise HTTPException(429, "会话已满，请关闭其他实验页或稍后再试。")
            key = secrets.token_urlsafe(24)
            self.tabs[key] = Tab(
                Session(self.mixture, capacity=CAPACITY),
                Timeline(self.calendar),
                date.today(),
                time.monotonic(),
            )
        tab = self.tabs.get(key)
        if tab is None:
            raise HTTPException(410, "会话已过期或服务已重启，请新建会话。")
        if a.action != "start" and a.version != tab.version:
            raise HTTPException(409, "会话状态已变化，请新建会话，避免重复写入。")

        result = {}
        if a.action == "advance":
            if not 1 <= a.days <= 365 or (date.max - tab.day).days < a.days:
                raise HTTPException(422, "请输入可推进的整数天数，范围为 1 到 365。")
            tab.day += timedelta(days=a.days)
            tab.version += 1
        elif a.action == "record":
            try:
                tab.record(a.text)
            except OverflowError:
                raise HTTPException(409, "来源轮号已达上限，请新建会话。") from None
            tab.version += 1
        elif a.action != "start":
            if not tab.concept.turn:
                raise HTTPException(422, "请先写入一条陈述。")
            if a.action == "recall":
                result = tab.timeline.recall(a.text, tab.day)
            else:
                result = tab.ask(self.decoder, None if a.action == "idle" else a.text)
        tab.touched = time.monotonic()
        return dict(
            session=key, version=tab.version, day=tab.day.isoformat(), turn=tab.concept.turn, **result
        )


@asynccontextmanager
async def lifespan(app):
    lab = Lab()
    app.state.lab = lab
    # Shared sparse layers publish transient expert counters during inference.
    app.state.lock = asyncio.Lock()

    async def cleanup():
        while True:
            await asyncio.sleep(30)
            async with app.state.lock:
                lab.reap()

    task = asyncio.create_task(cleanup())
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        lab.tabs.clear()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def local_only(request: Request, call_next):
    if request.headers.get("host") != f"{HOST}:{PORT}" or request.headers.get("origin", URL) != URL:
        return JSONResponse({"detail": "此实验页仅供本机访问。"}, status_code=403)
    response = await call_next(request)
    response.headers.update(
        {
            "Cache-Control": "no-store",
            "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": (
                "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                "connect-src 'self'; img-src data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
            ),
        }
    )
    return response


@app.get("/", response_class=HTMLResponse)
def index():
    return (ROOT / "n1_lab.html").read_text(encoding="utf-8")


@app.post("/api/action")
async def action(request: Request):
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
        raise HTTPException(415, "请使用 JSON 请求。")
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_BODY:
            raise HTTPException(413, "请求过长，请缩短输入。")
        data.extend(chunk)
    try:
        item = Action.model_validate_json(data)
    except ValidationError:
        # FastAPI's default validation details can include the user's entire input.
        raise HTTPException(422, "请求格式有误，请检查操作和输入。") from None
    async with app.state.lock:
        return await run_in_threadpool(app.state.lab.execute, item)


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=PORT)
    PORT = parser.parse_args().port
    URL = f"http://{HOST}:{PORT}"
    torch.set_num_threads(3)
    uvicorn.run(app, host=HOST, port=PORT, access_log=False, proxy_headers=False)
