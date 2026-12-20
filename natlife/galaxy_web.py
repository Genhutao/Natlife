"""Loopback-only chat UI for an already-running Galaxy API. No weights or key in the browser."""

from pathlib import Path
from typing import Literal
from urllib.parse import quote
from .roles import Role, current

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask
from starlette.middleware.trustedhost import TrustedHostMiddleware

API = "http://127.0.0.1:18081/v1"
PORT = 18082
HERE = Path(__file__).resolve().parent
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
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
        (HERE / "galaxy.html").read_text(encoding="utf8"),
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
    user: str = Field(max_length=2000)
    assistant: str = Field(max_length=1200)


class Card(BaseModel):
    name: str = Field(max_length=32)
    detail: str = Field(max_length=150)
    cue: str = Field(max_length=100)


class Prompt(BaseModel):
    persona: Card | None = None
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


@app.post("/chat")
async def chat(prompt: Prompt, request: Request):
    if (
        request.headers.get("origin") != f"http://{request.headers['host']}"
        or request.headers.get("x-galaxy") != "chat"
    ):
        raise HTTPException(403, "仅允许本机聊天页发起请求。")
    messages = prompt.messages()
    active, _ = current(messages)
    c = client()
    try:
        req = c.build_request(
            "POST",
            "/chat/completions",
            json={
                "model": "galaxy-v0.1",
                "stream": True,
                "stream_options": {"include_usage": True},
                "messages": messages,
                "temperature": prompt.temperature,
                "max_tokens": prompt.limit,
            },
        )
        response = await c.send(req, stream=True)
    except httpx.HTTPError:
        await c.aclose()
        raise HTTPException(503, "本机模型未连接，请检查 18081 端口的 Galaxy 服务。") from None
    if not response.is_success:
        await response.aclose()
        await c.aclose()
        raise HTTPException(502, f"模型接口返回 {response.status_code}，请稍后重试。")

    async def close():
        await response.aclose()
        await c.aclose()

    return StreamingResponse(
        response.aiter_bytes(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-store",
            "X-Galaxy-Role": quote(Card(**vars(active)).model_dump_json(), safe="") if active else "",
        },
        background=BackgroundTask(close),
    )


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=PORT, access_log=False)
