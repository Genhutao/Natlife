"""A user-requested local snapshot of the visible chat. No background logging."""

import json
from datetime import datetime
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError

MAX_BYTES = 768 * 1024


class Line(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    kind: Literal["user", "reply", "extra", "idle", "day"]
    text: str = Field(min_length=1, max_length=1024)
    detail: str = Field(default="", max_length=512)
    turn: int = Field(ge=0, le=2**32-1)
    signal: str = Field(default="", max_length=64)
    mood: str = Field(default="", max_length=64)


class Snapshot(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    lines: list[Line] = Field(min_length=1, max_length=512)


def store(folder: Path, data: dict):
    folder.mkdir(parents=True, exist_ok=True)
    now = datetime.now().astimezone()
    key = now.strftime("test_%Y%m%d_%H%M%S_") + uuid4().hex[:8] + ".json"
    raw = json.dumps(dict(created=now.isoformat(),**data),ensure_ascii=False,indent=2)
    with (folder / key).open("x",encoding="utf8") as f:
        f.write(raw)
    return key


def attach(app, authority, folder, components):
    @app.post("/review")
    async def save(request: Request):
        if request.headers.get("host") != authority or request.headers.get("origin") != "http://" + authority:
            raise HTTPException(403)
        if request.headers.get("content-type", "").split(";")[0].strip() != "application/json":
            raise HTTPException(415)
        body=bytearray()
        async for chunk in request.stream():
            if len(body)+len(chunk)>MAX_BYTES:
                raise HTTPException(413)
            body.extend(chunk)
        try:
            snap=Snapshot.model_validate_json(body)
        except ValidationError:
            raise HTTPException(422, "记录格式有误") from None
        try:
            name=store(folder,dict(components=components,**snap.model_dump()))
        except OSError:
            raise HTTPException(500,"无法写入本机目录") from None
        return dict(name=name, lines=len(snap.lines))
