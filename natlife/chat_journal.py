"""Local SQLite conversation journal and isolated N1 replay. No HTTP read endpoint."""

import argparse
import asyncio
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

HOME = Path(__file__).resolve().parent / "adapters" / "chat_reviews"
FIELDS = """input text turn tick mood role style day source sources signal track activity channel voluntary
recorded confidence intention continuation reader social speaker_view reflection focus growth pending_focus pending_work operation situation deliberation affective day_memory
ended reason floor timing_cue corrected delivery disposition adapted units move match pace thought_step
days auto case active""".split()
ACTIONS = ("say", "tick", "advance", "feedback", "undo", "exercise", "stop", "auto", "calibrate")
SCHEMA = """
create table if not exists chats(
 id text primary key, created text not null, components text not null, origin text not null
);
create table if not exists events(
 seq integer primary key, chat_id text not null references chats(id) on delete cascade,
 created text not null, turn integer, action text, request text, response text
);
create index if not exists by_session on events(chat_id,seq);
"""


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


class Journal:
    def __init__(self, folder=HOME):
        folder.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(folder / "conversations.sqlite3", timeout=2)
        self.db.execute("pragma foreign_keys=on")
        self.db.execute("pragma journal_mode=wal")
        self.db.executescript(SCHEMA)

    def close(self):
        self.db.close()

    def append(self, key, components, request, response, origin="web"):
        action = request.get("action")
        if action not in ACTIONS:
            raise ValueError("unknown conversation event")
        if origin not in ("web", "test", "replay"):
            raise ValueError("invalid origin")
        req = {
            k: v
            for k, v in request.items()
            if k in ("action", "text", "turn", "intent", "days", "exercise", "enabled", "calibration")
        }
        out = {k: response[k] for k in FIELDS if k in response}
        stamp = now()
        with self.db:
            if key is None:
                key = uuid4().hex
                self.db.execute(
                    "insert into chats values(?,?,?,?)", (key, stamp, encode(components), origin)
                )
            seq = self.db.execute(
                "insert into events(chat_id,created,turn,action,request,response) values(?,?,?,?,?,?)",
                (key, stamp, out.get("turn"), action, encode(req), encode(out)),
            ).lastrowid
        return key, seq

    def sessions(self, limit=12, origin="web"):
        return self.db.execute(
            """select c.id,max(e.created),count(*),sum(e.action='say'),c.components
                  from chats c join events e on e.chat_id=c.id
                  where c.origin=? group by c.id having sum(e.action='say')>0 order by max(e.seq) desc limit ?""",
            (origin, limit),
        ).fetchall()

    def rows(self, key, limit=None):
        sql = "select seq,created,request,response from events where chat_id=? order by seq"
        records = (
            self.db.execute(sql, (key,))
            if not limit
            else self.db.execute(sql + " desc limit ?", (key, limit))
        )
        data = [(s, t, json.loads(i), json.loads(o)) for s, t, i, o in records]
        return data if not limit else data[::-1]

    def delete(self, key):
        # Only a server-assigned current session ID may be removed by the page.
        with self.db:
            return self.db.execute("delete from chats where id=?", (key,)).rowcount


class Recording:
    """Per-connection opt-in. Record only final events accepted for delivery, never tentative inference."""

    def __init__(self, journal, components):
        self.journal = journal
        self.components = components
        self.enabled = False
        self.key = None
        self.count = 0

    def rotate(self):
        self.key = None
        self.count = 0

    def status(self):
        return dict(enabled=self.enabled, count=self.count, session=self.key[:10] if self.key else None)

    def accept(self, event, response):
        if not self.enabled or self.journal is None or event.action not in ACTIONS:
            return None
        request = event.model_dump(exclude_defaults=True)
        # Idle decisions are part of the replay stream, even if there was no message.
        self.key, _ = self.journal.append(self.key, self.components, request, response)
        self.count += 1
        return self.status()


def signals(rows):
    previous = None
    prompts = {}
    for seq, stamp, request, out in rows:
        flags = []
        text = out.get("text", "").strip()
        turn = out.get("turn", 0)
        if request["action"] == "say":
            prompts[turn] = request.get("text", "")
        if text and previous and text == previous:
            flags.append("连续重复")
        if (
            text
            and len(text) >= 2
            and any(text.strip("。！？?！") in s for s in list(prompts.values())[-3:])
        ):
            flags.append("与输入重合")
        if any(n > turn for n in out.get("sources") or [] if isinstance(n, int)):
            flags.append("来源轮次越界")
        if request["action"] in ("feedback", "undo"):
            flags.append("用户纠正" if request["action"] == "feedback" else "撤销")
        if text:
            previous = text
        yield seq, stamp, request, out, flags


def snapshot(path):
    d = json.loads(path.read_text(encoding="utf8"))
    rows = []
    for i, row in enumerate(d["lines"], 1):
        if row["kind"] == "user":
            rows.append(
                (
                    i,
                    d["created"],
                    dict(action="say", text=row["text"]),
                    dict(turn=row["turn"], signal=row.get("signal"), text=""),
                )
            )
        elif row["kind"] == "reply" and rows and rows[-1][2]["action"] == "say":
            rows[-1][-1]["text"] = row["text"]
        elif row["kind"] in ("extra", "idle"):
            rows.append(
                (
                    i,
                    d["created"],
                    dict(action="tick"),
                    dict(turn=row["turn"], text=row["text"], voluntary=row["kind"] == "extra"),
                )
            )
        elif row["kind"] == "day":
            rows.append((i, d["created"], dict(action="unknown_day"), dict(text=row["text"])))
    return rows


async def replay(rows, port):
    import websockets

    if not 1 <= port <= 65535:
        raise ValueError("invalid local port")
    async with websockets.connect(
        f"ws://127.0.0.1:{port}/session", origin=f"http://127.0.0.1:{port}", proxy=None
    ) as ws:
        await ws.recv()

        async def step(req):
            await ws.send(encode(req))
            while True:
                x = json.loads(await asyncio.wait_for(ws.recv(), 30))
                if x["type"] != "activity":
                    return x

        await step(dict(action="auto", enabled=False))
        changes = 0
        seen = 0
        for seq, _, req, prior in rows:
            if req["action"] == "auto":
                continue
            if req["action"] not in ACTIONS:
                raise ValueError("manual snapshot lacks simulated clock information")
            fresh = await step(req)
            if fresh["type"] == "error":
                print(seq, "无法重放", fresh["message"])
                return
            if req.get("text") or fresh.get("text") or prior.get("text"):
                seen += 1
                changed = prior.get("text") != fresh.get("text")
                changes += int(changed)
                print(
                    seq,
                    req.get("text", req["action"]),
                    prior.get("text"),
                    "→",
                    fresh.get("text"),
                    fresh.get("signal"),
                    fresh.get("sources", []),
                )
        print(f"隔离重放 {seen} 条，回复变化 {changes} 条。变化需要逐条复核。")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--list", action="store_true")
    p.add_argument("--id")
    p.add_argument("--snapshot", action="store_true")
    p.add_argument("--tail", type=int, default=40)
    p.add_argument("--flags", action="store_true")
    p.add_argument("--all-events", action="store_true")
    p.add_argument("--replay", type=int)
    p.add_argument("--detail", action="store_true")
    a = p.parse_args()
    if a.snapshot:
        path = max(HOME.glob("test_*.json"), key=lambda x: x.stat().st_mtime_ns, default=None)
        if not path:
            print("还没有手动保存的测试。")
            return
        print(path.name, "手动快照未记录静默步骤。")
        rows = snapshot(path)
    else:
        j = Journal()
        try:
            sessions = j.sessions(10000 if a.id else 15)
            if a.list:
                for key, stamp, n, spoken, model in sessions:
                    print(key[:10], stamp, "事件", n, "输入", spoken, model)
                return
            found = [s for s in sessions if not a.id or s[0].startswith(a.id)]
            if not found or a.id and len(found) != 1:
                print("没有符合条件的唯一会话。")
                return
            key, stamp, n, _, model = found[0]
            print(key[:10], stamp, "事件", n, model)
            rows = j.rows(key)
        finally:
            j.close()
    if a.replay:
        asyncio.run(replay(rows, a.replay))
        return
    filtered = [
        r
        for r in signals(rows)
        if (not a.flags or r[-1]) and (a.all_events or r[2]["action"] != "tick" or r[3].get("text"))
    ]
    for seq, stamp, req, out, flags in filtered[-max(1, a.tail) :]:
        name = "主动发言" if out.get("voluntary") else req["action"]
        print(
            seq,
            stamp[11:19],
            f"#{out.get('turn', '-')}",
            req.get("text", name),
            "→",
            out.get("text", ""),
            out.get("signal", ""),
            out.get("style", ""),
            out.get("sources", []),
            " ".join(flags),
        )
        if a.detail:
            print(encode(out))


if __name__ == "__main__":
    main()
