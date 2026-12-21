"""Budgeted, resumable text distillation. Inputs are synthetic and HTTP redirects are disabled."""

import argparse
import json
import os
import random
import re
import sqlite3
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

import requests

from .studio import form_task, parse_chat

HOME = Path(__file__).parent / "adapters" / "studio"
MAX_TOKENS = 4_999_999_999


def credentials(path=None):
    if path:
        parts = re.split(r"[\s,，;；]+", Path(path).read_text(encoding="utf-8-sig").strip())
        if len(parts) != 3:
            raise ValueError("expected endpoint, key and model")
        base, key, model = parts
    else:
        base, key, model = (os.environ.get("DISTILL_" + p, "") for p in ("BASE_URL", "API_KEY", "MODEL"))
    url = urlsplit(base)
    if (
        url.scheme != "https"
        or not url.hostname
        or url.username
        or url.password
        or url.query
        or url.fragment
        or url.path.strip("/") not in ("", "api", "api/v1", "v1")
    ):
        raise ValueError("use a direct https inference endpoint")
    if (
        not key
        or not model
        or key in base
        or key in model
        or not re.fullmatch(r"[a-zA-Z0-9_.:/-]{1,128}", model)
    ):
        raise ValueError("missing key or model")
    return (
        base.rstrip("/")
        + ("/chat/completions" if base.rstrip("/").endswith("/v1") else "/v1/chat/completions"),
        key,
        model,
    )


class Ledger:
    def __init__(self, path):
        path.parent.mkdir(exist_ok=True, parents=True)
        self.db = sqlite3.connect(path, timeout=15, isolation_level=None, check_same_thread=False)
        self.lock = threading.Lock()
        self.db.executescript("""
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS requests (
            id INTEGER PRIMARY KEY, uid TEXT NOT NULL, serial INTEGER, family TEXT, model TEXT,
            started REAL, elapsed REAL, reserved INTEGER, charged INTEGER, used_input INTEGER, used_output INTEGER,
            status TEXT, batch TEXT
        );
        CREATE INDEX IF NOT EXISTS by_uid ON requests(uid);
        CREATE TABLE IF NOT EXISTS accepted(
            uid TEXT PRIMARY KEY, serial INTEGER, family TEXT, level TEXT, payload TEXT NOT NULL,
            version TEXT, seed INTEGER, model TEXT
        );
        """)

    def close(self):
        self.db.close()

    def begin(self, t, model, batch, limit, global_limit, attempts):
        # Reserve for input bytes plus message markup and maximum possible generation.
        reserve = len(json.dumps(t.messages, ensure_ascii=False).encode()) + t.cap + 512
        k = t.uid
        with self.lock:
            con = self.db
            con.execute("BEGIN IMMEDIATE")
            try:
                if con.execute("select 1 from accepted where uid=?", (k,)).fetchone():
                    return "existing"
                count, active = con.execute(
                    "select count(case when batch=? then 1 end),max(status='inflight') from requests where uid=?",
                    (batch, k),
                ).fetchone()
                if count >= attempts or active:
                    return "skipped"
                total, spent = con.execute(
                    "select coalesce(sum(charged),0),coalesce(sum(case when batch=? then charged else 0 end),0) from requests",
                    (batch,),
                ).fetchone()
                if total + reserve > min(MAX_TOKENS, global_limit) or spent + reserve > limit:
                    return "budget"
                row = con.execute(
                    """insert into requests(uid,serial,family,model,started,reserved,charged,status,batch)
                            values(?,?,?,?,?,?,?,'inflight',?)""",
                    (k, t.serial, t.family, model, time.time(), reserve, reserve, batch),
                )
                return row.lastrowid
            finally:
                con.commit()

    def end(self, i, t, model, code, usage, result):
        with self.lock:
            con = self.db
            con.execute("BEGIN IMMEDIATE")
            try:
                row = con.execute(
                    "select started,reserved from requests where id=? and uid=? and model=? and status='inflight'",
                    (i, t.uid, model),
                ).fetchone()
                if row is None:
                    raise ValueError("invalid reservation")
                started, reserve = row
                if not isinstance(usage, dict):
                    usage = {}
                p, c, u = (usage.get(k) for k in ("prompt_tokens", "completion_tokens", "total_tokens"))
                if (
                    not all(type(v) == int and v >= 0 for v in (p, c, u))
                    or u <= 0
                    or p <= 0
                    or u < p + c
                ):
                    p, c, u = None, None, reserve
                con.execute(
                    "update requests set elapsed=?,charged=?,used_input=?,used_output=?,status=? where id=?",
                    (time.time() - started, u, p, c, code, i),
                )
                if result and code == "ok":
                    con.execute(
                        "insert or ignore into accepted values(?,?,?,?,?,?,?,?)",
                        (
                            t.uid,
                            t.serial,
                            t.family,
                            t.level,
                            json.dumps(result, ensure_ascii=False),
                            t.version,
                            t.seed,
                            model,
                        ),
                    )
                con.commit()
            except BaseException:
                con.rollback()
                raise
            return u > reserve

    def stats(self, batch):
        with self.lock:
            costs = self.db.execute(
                "select count(*),sum(used_input),sum(used_output),sum(charged) from requests where batch=?",
                (batch,),
            ).fetchone()
            statuses = dict(
                self.db.execute(
                    "select status,count(*) from requests where batch=? group by status", (batch,)
                )
            )
            used = self.db.execute("select coalesce(sum(charged),0) from requests").fetchone()[0]
            return dict(
                requests=costs[0],
                input=costs[1],
                output=costs[2],
                charged=costs[3],
                all_batches=used,
                status=statuses,
            )


def query(auth, t, quiet=True):
    url, key, model = auth
    payload = dict(
        model=model,
        messages=t.messages,
        max_tokens=t.cap,
        stream=False,
        temperature=0.25 if t.version.startswith(("judge", "long", "verify")) else 0.82,
    )
    if quiet:
        payload["thinking"] = {"type": "disabled"}
    usage = {}
    try:
        r = requests.post(
            url,
            json=payload,
            headers={"Authorization": "Bearer " + key},
            timeout=(12, 115),
            allow_redirects=False,
        )
        if r.status_code != 200:
            return "http_" + str(r.status_code), usage, None
        data = r.json()
        if isinstance(data.get("usage"), dict):
            usage = data["usage"]
        record = data["choices"][0]
        if record.get("finish_reason") not in ("stop", "end_turn"):
            return "incomplete", usage, None
        answer = record["message"]["content"]
        if not isinstance(answer, str) or key in answer:
            return "invalid", usage, None
        if t.version == "prose1":
            from .prose import parse_article

            result = parse_article(answer)
        elif t.version == "verify1":
            from .prose import parse_review

            result = parse_review(t, answer)
        elif t.version.startswith("judge"):
            from .studio_grade import parse_score

            result = parse_score(t, answer)
        elif t.version.startswith("long"):
            from .synthetic_long import parse_grounded

            try:
                result = parse_grounded(t, answer)
            except json.JSONDecodeError:
                return "serialization", usage, None
            except ValueError:
                return "disagreement", usage, None
        else:
            result = parse_chat(answer)
        return "ok", usage, result
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        return "format", usage, None
    except requests.exceptions.Timeout:
        return "timeout", usage, None
    except requests.exceptions.RequestException:
        return "network", usage, None


def run(args):
    credential = credentials(args.credentials)
    model = credential[2]
    ledger = Ledger(HOME / "usage.sqlite3")
    lock = threading.Lock()
    stop = threading.Event()
    status = Counter()

    def work(t):
        for retry in range(args.attempts):
            if stop.is_set():
                return
            entry = ledger.begin(t, model, args.batch, args.limit, args.global_limit, args.attempts)
            if isinstance(entry, str):
                if entry == "budget":
                    stop.set()
                return
            code, cost, data = query(credential, t, not args.reason)
            if ledger.end(entry, t, model, code, cost, data):
                stop.set()
            with lock:
                status[code] += 1
                n = sum(status.values())
                if (
                    code.startswith("http_4")
                    and code not in ("http_400", "http_408", "http_429")
                    or code.startswith("http_3")
                ):
                    stop.set()
                if (
                    n >= 6
                    and (n - status["ok"]) / n > 0.55
                    or status["http_400"] >= 6
                    and status["http_400"] / n > 0.2
                ):
                    stop.set()
                if n <= 3 or n % 20 == 0 or stop.is_set():
                    print(args.batch, ledger.stats(args.batch), flush=True)
            if code in ("ok", "http_400", "disagreement") or retry + 1 == args.attempts:
                return
            if stop.wait(min(45, (4 if code == "http_429" else 1) * 2**retry + random.random())):
                return

    if args.judge or getattr(args, "verify", False):
        if args.judge:
            from .studio_grade import tasks
        else:
            from .prose import reviews as tasks

        review = list(tasks(ledger.db, args.start, args.count, args.seed))

        def task(i, seed):
            return review[i]

        args.start = 0
        args.count = len(review)
    elif getattr(args, "prose", False):
        from .prose import form_task as task
    elif args.long:
        from .synthetic_long import form_task as task
    else:
        task = form_task
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for start in range(args.start, args.start + args.count, 4 * args.workers):
                if stop.is_set():
                    break
                list(
                    pool.map(
                        work,
                        (
                            task(i, args.seed)
                            for i in range(start, min(args.start + args.count, start + 4 * args.workers))
                        ),
                    )
                )
    finally:
        print("finished", args.batch, ledger.stats(args.batch), flush=True)
        ledger.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--credentials", type=Path)
    ap.add_argument("--count", type=int, default=20)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--seed", type=int, default=27138)
    ap.add_argument("--workers", type=int, choices=range(1, 17), default=3)
    ap.add_argument("--attempts", type=int, choices=range(1, 5), default=2)
    ap.add_argument("--limit", type=int, required=True)
    ap.add_argument("--global-limit", type=int, default=1_000_000)
    ap.add_argument("--batch", required=True)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--long", action="store_true")
    group.add_argument("--judge", action="store_true")
    group.add_argument("--prose", action="store_true")
    group.add_argument("--verify", action="store_true")
    ap.add_argument("--reason", action="store_true")
    args = ap.parse_args()
    if (
        not re.fullmatch("[a-zA-Z0-9_]{1,60}", args.batch)
        or min(args.count, args.limit, args.global_limit) <= 0
        or args.start < 0
    ):
        ap.error("invalid range")
    run(args)


if __name__ == "__main__":
    main()
