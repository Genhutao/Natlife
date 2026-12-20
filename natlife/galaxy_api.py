"""Local text-only OpenAI chat endpoint for the Galaxy v0.1 release."""

import asyncio
import json
import secrets
import time
from contextlib import asynccontextmanager
from typing import Literal
from uuid import uuid4

import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, ValidationError

from .distill import messages_to_prompt_ids
from .galaxy_runtime import ADAPTERS, Galaxy

MODEL = "galaxy-v0.1"
KEY_FILE = ADAPTERS / "local_api.key"
PORT = 18081


class Chat(BaseModel):
    model: str = MODEL
    messages: list[dict] = Field(min_length=1)
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, gt=0, le=1)
    max_tokens: int | None = Field(default=None, gt=0)
    max_completion_tokens: int | None = Field(default=None, gt=0)
    stream: bool = False
    stream_options: dict | None = None
    n: Literal[1] = 1


def normalize(items):
    messages = []
    for item in items:
        role = item.get("role")
        if role == "developer":
            role = "system"
        content = item.get("content")
        if isinstance(content, list):
            if not all(
                isinstance(c, dict) and c.get("type") == "text" and isinstance(c.get("text"), str)
                for c in content
            ):
                raise ValueError("Only text content is supported.")
            content = "".join(c["text"] for c in content)
        if role not in ("system", "user", "assistant") or not isinstance(content, str):
            raise ValueError("Expected text messages with system, user or assistant roles.")
        if content.strip():
            messages.append(dict(role=role, content=content))
    if not messages or messages[-1]["role"] != "user":
        raise ValueError("End the conversation with a user message.")
    return messages


def error(message, status=400):
    return JSONResponse(
        {
            "error": {
                "message": message,
                "type": "authentication_error" if status == 401 else "invalid_request_error",
            }
        },
        status_code=status,
    )


@torch.no_grad()
def decode(fw, prompt, limit, body):
    """Same cache, sampling and stop semantics as Adhara2.generate, with text deltas."""
    from neural.tokenizer import EOS_ID, USER_ID, SEP_ID

    ids, emitted = [], ""
    cache = None
    step = prompt
    reason = "length"
    for _ in range(limit):
        out = fw.model(torch.tensor([step]), use_live_memory=False, past_kv=cache)
        cache = out["present_kv"]
        token = fw.model._sample_next_token(
            out["logits"][:, -1, :],
            seen_tokens=set(),
            temperature=body.temperature or 0.0,
            top_p=body.top_p or 0.9,
            top_k=50,
            repetition_penalty=1.0,
        )
        del out
        if token in (EOS_ID, USER_ID, SEP_ID):
            reason = "stop"
            break
        step = [token]
        ids.append(token)
        # Byte fallback tokens can split a Chinese character across steps.
        text = fw.tokenizer.decode(ids).rstrip("\ufffd").strip()
        if len(text) > len(emitted):
            yield text[len(emitted) :], None, len(ids)
            emitted = text
    yield "", reason, len(ids)


@asynccontextmanager
async def lifespan(app):
    if not KEY_FILE.exists():
        KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
        with KEY_FILE.open("x", encoding="ascii") as f:
            f.write("sk-galaxy-" + secrets.token_urlsafe(30))
    app.state.key = KEY_FILE.read_bytes().strip()
    if not app.state.key:
        raise ValueError("Empty API key")
    app.state.lock = asyncio.Lock()
    galaxy = Galaxy(
        context=ADAPTERS / "galaxy24.pt",
        social=ADAPTERS / "social_balanced.pt",
        skills=ADAPTERS / "skills36.pt",
        threads=4,
    )
    for lane in galaxy.adapters:
        print("Loading", lane, flush=True)
        galaxy.get(lane)
    app.state.galaxy = galaxy
    yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"(https?://(localhost|127\.0\.0\.1)(:\d+)?|tauri://localhost|app://.*|null)",
    allow_headers=["*"],
    allow_methods=["GET", "POST"],
)


def authorized(request):
    scheme, _, value = request.headers.get("authorization", "").partition(" ")
    return scheme.lower() == "bearer" and secrets.compare_digest(value.encode(), request.app.state.key)


@app.get("/v1/models")
async def models(request: Request):
    if not authorized(request):
        return error("Invalid local API key.", 401)
    return {
        "object": "list",
        "data": [{"id": MODEL, "object": "model", "created": 0, "owned_by": "natlife"}],
    }


@app.post("/v1/chat/completions")
async def chat(request: Request):
    if not authorized(request):
        return error("Invalid local API key.", 401)
    try:
        body = Chat.model_validate(await request.json())
        messages = normalize(body.messages)
    except (ValidationError, ValueError):
        return error("Expected a text chat request ending with a user message.")
    if body.model != MODEL:
        return error(f"Use model {MODEL}.", 404)
    galaxy = request.app.state.galaxy
    lane, prepared = galaxy.prepare(messages)
    fw = galaxy.get(lane).fw
    ids = messages_to_prompt_ids(fw.tokenizer, prepared)
    limit = min(body.max_completion_tokens or body.max_tokens or 256, fw.eff_ctx - len(ids))
    if limit < 1:
        return error(f"Context limit is {fw.eff_ctx} tokens.")
    common = dict(id="chatcmpl-" + uuid4().hex, model=MODEL, created=int(time.time()))

    def usage(count):
        return dict(prompt_tokens=len(ids), completion_tokens=count, total_tokens=len(ids) + count)

    async def generate():
        async with request.app.state.lock:
            gen = decode(fw, ids, limit, body)
            while True:
                delta, reason, count = await asyncio.to_thread(next, gen)
                yield delta, reason, count
                if reason:
                    break

    async def events():
        def chunk(delta, reason=None, stats=None):
            choices = [] if stats else [dict(index=0, delta=delta, finish_reason=reason)]
            data = dict(**common, object="chat.completion.chunk", choices=choices)
            if stats:
                data["usage"] = stats
            return "data: " + json.dumps(data, ensure_ascii=False) + "\n\n"

        yield chunk({"role": "assistant", "content": ""})
        async for text, reason, count in generate():
            yield chunk({"content": text} if text else {}, reason)
        if (body.stream_options or {}).get("include_usage"):
            yield chunk({}, stats=usage(count))
        yield "data: [DONE]\n\n"

    if body.stream:
        return StreamingResponse(
            events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
        )
    parts = []
    async for text, reason, count in generate():
        parts.append(text)
    choice = dict(index=0, message=dict(role="assistant", content="".join(parts)), finish_reason=reason)
    return dict(**common, object="chat.completion", choices=[choice], usage=usage(count))


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=PORT, access_log=False)
