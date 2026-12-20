"""Loopback-only chat UI for an already-running Galaxy API. No weights or key in the browser."""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import quote

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .galaxy_runtime import ADAPTERS
from .roles import Role
from .scenes import scene_role
from .web_life import WebLife

API = "http://127.0.0.1:18081/v1"
PORT = 18082
HERE = Path(__file__).resolve().parent
UI_FILE = HERE / "galaxy.html"


@asynccontextmanager
async def lifespan(app):
    life = WebLife(ADAPTERS / "web_life", client)
    app.state.life = await life.start()
    try:
        yield
    finally:
        await life.close()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])


def client():
    try:
        key = (HERE / "adapters" / "local_api.key").read_text(encoding="ascii").strip()
    except OSError:
        raise HTTPException(503, "请先启动本机 Galaxy 接口。") from None
    return httpx.AsyncClient(
        base_url=API,
        headers={"Authorization": "Bearer " + key},
        timeout=httpx.Timeout(180, connect=3),
        trust_env=False,
    )


@app.get("/", response_class=HTMLResponse)
def page():
    return HTMLResponse(
        UI_FILE.read_text(encoding="utf8"),
        headers={
            "Content-Security-Policy": "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
            "Cache-Control": "no-store",
            "Referrer-Policy": "no-referrer",
        },
    )


@app.get("/status")
async def status():
    try:
        async with client() as c:
            r = await c.get("/models", timeout=4)
            return {"online": r.is_success and any(m["id"] == "galaxy-v0.1" for m in r.json()["data"])}
    except httpx.HTTPError:
        return {"online": False}


class Turn(BaseModel):
    private: bool = False
    user: str = Field(max_length=2000)
    assistant: str = Field(max_length=1200)


class Card(BaseModel):
    name: str = Field(max_length=32)
    detail: str = Field(max_length=150)
    cue: str = Field(max_length=100)


class Prompt(BaseModel):
    persona: Card | None = None
    recall_query: str = Field(default="", max_length=2000)
    memory: bool = True
    mode: Literal["auto", "act", "plan", "both", "think", "write", "parallel"] = "auto"
    practice: bool = False
    focus: list[Annotated[str, Field(max_length=100)]] = Field(default_factory=list, max_length=12)
    history: list[Turn] = Field(max_length=6)
    text: str = Field(min_length=1, max_length=2000)
    temperature: float = Field(ge=0, le=1)
    limit: Literal[64, 128, 256, 512]

    def messages(self):
        history = []
        budget = 1200
        for pair in reversed(self.history):
            budget -= len(pair.user) + len(pair.assistant)
            if budget < 0:
                break
            history[:0] = [
                dict(role="user", content=pair.user),
                dict(role="assistant", content=pair.assistant),
            ]
        if self.persona:
            history.insert(0, Role(**self.persona.model_dump()).packet())
        return history + [dict(role="user", content=self.text)]


def same_origin(request):
    if request.headers.get("x-galaxy") != "chat" or (
        request.method != "GET" and request.headers.get("origin") != f"http://{request.headers['host']}"
    ):
        raise HTTPException(403, "仅允许本机聊天页发起请求。")
    return request.app.state.life


@app.get("/life")
async def status_life(request: Request):
    return same_origin(request).status()


class Action(BaseModel):
    action: Literal[
        "pause", "resume", "idle", "forget", "save", "verify", "retire", "stop", "reset_context"
    ]
    id: str = Field(default="", max_length=100)
    text: str | None = Field(default=None, max_length=1200)


@app.post("/life")
async def control(item: Action, request: Request):
    life = same_origin(request)
    try:
        if item.action == "reset_context":
            life.clear_context()
        elif item.action == "pause":
            life.idle_enabled = False
            life.idle._wake.set()
        elif item.action == "resume":
            life.idle_enabled = True
            life.idle.idle_error = None
            life.idle._wake.set()
        elif item.action == "idle":
            life.request_idle()
        elif item.action == "stop":
            if life.active == item.id and life.current_engine:
                life.current_engine.stop()
        elif item.action == "forget":
            if not life.memory.forget(item.id):
                raise ValueError("记录不存在")
            life.clear_context()
            life.note("遗忘", "已撤销经历和派生主题，下次空闲重建索引")
        elif item.action == "save":
            if not life.memory.remember(item.text or "", explicit=True):
                raise ValueError("未保存，请检查是否重复或包含敏感信息")
            life.note("手动记忆", "已保存到 L2")
        elif item.action == "verify":
            return life.verify(item.id, item.text)
        elif item.action == "retire":
            life.habits.retire(item.id)
        return {"ok": True}
    except ValueError as e:
        raise HTTPException(400, str(e)) from None


@app.post("/chat")
async def chat(prompt: Prompt, request: Request):
    from uuid import uuid4

    life = same_origin(request)
    active, _ = scene_role(prompt.messages())
    rid = uuid4().hex
    return StreamingResponse(
        life.stream(prompt, rid),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-store",
            "X-Galaxy-Id": rid,
            "X-Galaxy-Role": quote(Card(**vars(active)).model_dump_json(), safe="") if active else "",
        },
    )


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=PORT, access_log=False)
