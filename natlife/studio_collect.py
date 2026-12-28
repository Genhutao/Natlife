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


def select_teacher(auth, teacher):
    if teacher is None:
        return auth
    endpoint, key, _ = auth
    if key in teacher or not re.fullmatch(r"[a-zA-Z0-9_.:/-]{1,128}", teacher):
        raise ValueError("invalid teacher model")
    return endpoint, key, teacher


class Ledger:
    def __init__(self, path):
        path.parent.mkdir(exist_ok=True, parents=True)
        self.db = sqlite3.connect(path, timeout=90, isolation_level=None, check_same_thread=False)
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
        BEGIN IMMEDIATE;
        CREATE TABLE IF NOT EXISTS batch_totals (
            batch TEXT PRIMARY KEY NOT NULL,
            cost INTEGER NOT NULL CHECK(cost >= 0)
        );
        CREATE INDEX IF NOT EXISTS by_batch ON requests(batch);
        CREATE INDEX IF NOT EXISTS by_group ON accepted(version,seed,serial);
        CREATE INDEX IF NOT EXISTS by_grade ON accepted(version,level);
        -- Reconcile once on startup under the same writer lock as the
        -- triggers. Legacy workers still inserting into requests are counted.
        DELETE FROM batch_totals;
        INSERT INTO batch_totals SELECT batch, SUM(charged) FROM requests GROUP BY batch;
        CREATE TRIGGER IF NOT EXISTS charge_reservation AFTER INSERT ON requests
        BEGIN
            INSERT INTO batch_totals VALUES(NEW.batch, NEW.charged)
              ON CONFLICT(batch) DO UPDATE SET cost=cost + excluded.cost;
        END;
        CREATE TRIGGER IF NOT EXISTS charge_settlement AFTER UPDATE OF charged,batch ON requests
        BEGIN
            UPDATE batch_totals SET cost=cost - OLD.charged WHERE batch=OLD.batch;
            INSERT INTO batch_totals VALUES(NEW.batch, NEW.charged)
              ON CONFLICT(batch) DO UPDATE SET cost=cost + excluded.cost;
        END;
        CREATE TRIGGER IF NOT EXISTS remove_reservation AFTER DELETE ON requests
        BEGIN
            UPDATE batch_totals SET cost=cost - OLD.charged WHERE batch=OLD.batch;
        END;
        COMMIT;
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
                    "select coalesce(sum(cost),0),coalesce(sum(case when batch=? then cost else 0 end),0) from batch_totals",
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
            used = self.db.execute("select coalesce(sum(cost),0) from batch_totals").fetchone()[0]
            return dict(
                requests=costs[0],
                input=costs[1],
                output=costs[2],
                charged=costs[3],
                all_batches=used,
                status=statuses,
            )


def classify_failure(response):
    # Keep external diagnostics private. Only bounded categories reach the ledger.
    status = response.status_code
    if status != 400:
        return "http_" + str(status)
    try:
        obj = response.json()
    except (ValueError, TypeError, AttributeError):
        return "http_400"
    if not isinstance(obj, dict):
        return "http_400"
    msg = str(obj.get("error", "")).casefold()
    if re.search(r"\bstream\b", msg) and "upstream" not in msg:
        return "http_400_format"
    for kind, terms in (
        (
            "content",
            (
                "moderation",
                "content_filter",
                "content policy",
                "inappropriate",
                "sensitive",
                "安全",
                "敏感",
                "违规",
                "content management",
            ),
        ),
        (
            "budget",
            (
                "exceeded your current quota",
                "insufficient_quota",
                "insufficient funds",
                "no balance",
                "insufficient balance",
                "余额不足",
                "额度已用尽",
            ),
        ),
        ("length", ("length", "max_tokens", "maximum context", "长度", "token limit")),
        (
            "format",
            (
                "format",
                "parameter",
                "messages",
                "invalid request",
                "参数",
                "schema",
                "thinking",
                "stream_options",
                "temperature",
            ),
        ),
        (
            "service",
            (
                "upstream",
                "busy",
                "quota",
                "capacity",
                "overload",
                "timeout",
                "server",
                "rate",
                "上游",
                "超时",
                "繁忙",
            ),
        ),
    ):
        if any(x in msg for x in terms):
            return "http_400_" + kind
    return "http_400"


def query(auth, t, quiet=True):
    url, key, model = auth
    payload = dict(
        model=model,
        messages=t.messages,
        max_tokens=t.cap,
        stream=False,
        temperature=0.25 if t.version.startswith(("judge", "long", "verify", "program2_audit")) else 0.82,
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
            return classify_failure(r), usage, None
        data = r.json()
        if isinstance(data.get("usage"), dict):
            usage = data["usage"]
        record = data["choices"][0]
        if record.get("finish_reason") not in ("stop", "end_turn"):
            return "incomplete", usage, None
        answer = record["message"]["content"]
        if not isinstance(answer, str) or key in answer:
            return "invalid", usage, None
        if t.version == "program2_problem":
            from .program_teacher import parse_problem

            try:
                result = parse_problem(answer)
            except ValueError as exc:
                return "format_" + str(exc)[:40], usage, None
        elif t.version.startswith("program2_solution"):
            from .program_teacher import parse_solution

            try:
                result = parse_solution(answer)
            except ValueError as exc:
                return "format_" + str(exc)[:40], usage, None
        elif t.version.startswith("program2_audit"):
            from .program_teacher import parse_audit

            try:
                result = parse_audit(answer)
            except ValueError as exc:
                return "format_" + str(exc)[:40], usage, None
        elif t.version in ("listen1", "judge_listen1"):
            from .listening_teacher import grade, read

            result = (read if t.version == "listen1" else grade)(t, answer)
        elif t.version in ("release_voice1", "judge_release_voice2"):
            from .day_release import REVIEW, extract
            from .day_release import parse_review as review_release

            result = review_release(t, answer) if t.version == REVIEW else extract(t, answer)
        elif t.version == "judge_resonate2":
            from .resonance_teacher import parse_review as parse_resonance_review

            result = parse_resonance_review(t, answer)
        elif t.version == "resonate2":
            from .resonance_teacher import extract as extract_responses

            result = extract_responses(t, answer)
        elif t.version == "narrative2":
            from .native_pattern_narrative import extract as extract_narratives

            result = extract_narratives(t, answer)
        elif t.version == "judge_narrative3":
            from .native_pattern_narrative import parse_review as parse_narrative_review

            result = parse_narrative_review(t, answer)
        elif t.version == "surface1":
            from .native_pattern_teacher import extract as extract_surfaces

            result = extract_surfaces(t, answer)
        elif t.version == "judge_cross2":
            from .studio_forks import consistent

            result = consistent(t, answer)
        elif t.version == "fork2":
            from .studio_forks import shared

            result = shared(t, answer)
        elif t.version in ("fork1", "judge_fork1"):
            from .studio_forks import extract, validate

            result = (extract if t.version == "fork1" else validate)(t, answer)
        elif t.version in ("clue1", "clue_test1"):
            from .cue_distill import check, extract

            result = (extract if t.version == "clue1" else check)(t, answer)
        elif t.version in ("clause1", "clause2"):
            from .paraphrase import parse_pairs

            result = parse_pairs(answer, compact=(t.version == "clause2"))
        elif t.version == "prose1":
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
    credential = select_teacher(credentials(args.credentials), getattr(args, "teacher", None))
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
                    and not code.startswith("http_400")
                    and code not in ("http_408", "http_429")
                    or code.startswith("http_3")
                    or code == "http_400_budget"
                ):
                    stop.set()
                if (
                    (not getattr(args, "program", False) and n >= 6
                     and (n - status["ok"]) / n > 0.55)
                    or sum(v for k, v in status.items() if k.startswith("http_400")) >= max(8, n * 0.25)
                ):
                    stop.set()
                if n <= 3 or n % 20 == 0 or stop.is_set():
                    print(args.batch, ledger.stats(args.batch), flush=True)
            if (
                code.startswith("http_400")
                or code in ("ok", "disagreement")
                or retry + 1 == args.attempts
            ):
                return
            if stop.wait(min(45, (4 if code == "http_429" else 1) * 2**retry + random.random())):
                return

    program_stage = getattr(args, "program_stage", None)
    if program_stage in ("solution", "audit"):
        if program_stage == "solution":
            from .program_teacher import solution_tasks as tasks
        else:
            from .program_teacher import audits as tasks
        review = list(tasks(ledger.db, args.start, args.count, args.seed))
        def task(i, seed):
            return review[i]
        args.start = 0
        args.count = len(review)
    elif (
        args.judge or getattr(args, "verify", False)
        or getattr(args, "clue_test", False) or getattr(args, "fork_test", False)
        or getattr(args, "fork_cross", False)
        or getattr(args, "narrative_test", False) or getattr(args, "resonance_test", False)
    ):
        if getattr(args, "listening_and_grade", False):
            from .listening_teacher import reviews as tasks
        elif getattr(args, "release_and_grade", False):
            from .day_release import reviews as tasks
        elif getattr(args, "resonance_test", False):
            from .resonance_teacher import reviews as tasks
        elif getattr(args, "narrative_test", False):
            from .native_pattern_narrative import reviews as tasks
        elif getattr(args, "fork_cross", False):
            from .studio_forks import crosses as tasks
        elif getattr(args, "fork_test", False):
            from .studio_forks import tasks
        elif getattr(args, "clue_test", False):
            from .cue_distill import audits as tasks
        elif args.judge:
            from .studio_grade import tasks
        else:
            from .prose import reviews as tasks

        review = list(tasks(ledger.db, args.start, args.count, args.seed))

        def task(i, seed):
            return review[i]

        args.start = 0
        args.count = len(review)
    elif getattr(args, "program", False):
        from .program_teacher import form_task as task
    elif getattr(args, "listening_and_grade", False):
        from .listening_teacher import form_task as task
    elif getattr(args, "release_and_grade", False):
        from .day_release import form_task as task
    elif getattr(args, "resonance", False):
        from .resonance_teacher import form_task as task
    elif getattr(args, "narratives", False):
        from .native_pattern_narrative import form_task as task
    elif getattr(args, "surfaces", False):
        from .native_pattern_teacher import form_task as task
    elif getattr(args, "shared", False):
        from .studio_forks import shared_task as task
    elif getattr(args, "forks", False):
        from .studio_forks import form_task as task
    elif getattr(args, "clues", False):
        from .cue_distill import form_task as task
    elif getattr(args, "pairs", False):
        from .paraphrase import form_task as task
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
    return stop.is_set()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--credentials", type=Path)
    ap.add_argument("--teacher", help="use this model ID at the configured teacher endpoint")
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
    ap.add_argument("--program", action="store_true",
                    help="Generate execution-verified algorithm tasks and independent tests")
    group.add_argument("--judge", action="store_true")
    group.add_argument("--generate-and-grade", action="store_true",
                       help="Synthesize studio dialogues and independently grade each chunk under one cap")
    group.add_argument("--prose", action="store_true")
    group.add_argument("--pairs", action="store_true")
    group.add_argument("--verify", action="store_true")
    group.add_argument("--clues", action="store_true")
    group.add_argument("--clue-test", action="store_true")
    group.add_argument("--forks", action="store_true")
    group.add_argument("--shared", action="store_true")
    group.add_argument("--surfaces", action="store_true")
    group.add_argument("--narratives", action="store_true")
    group.add_argument("--release-and-grade", action="store_true")
    group.add_argument("--listening-and-grade", action="store_true")
    group.add_argument("--resonance", action="store_true")
    group.add_argument("--resonance-test", action="store_true")
    group.add_argument("--narrative-test", action="store_true")
    group.add_argument("--fork-test", action="store_true")
    group.add_argument("--fork-cross", action="store_true")
    ap.add_argument("--reason", action="store_true")
    args = ap.parse_args()
    if (
        not re.fullmatch("[a-zA-Z0-9_]{1,60}", args.batch)
        or min(args.count, args.limit, args.global_limit) <= 0
        or args.start < 0
    ):
        ap.error("invalid range")
    if args.generate_and_grade and getattr(args, "program", False):
        program_synthesize(args)
    elif args.generate_and_grade or args.release_and_grade or args.listening_and_grade:
        synthesize_and_grade(args)
    else:
        run(args)


def program_synthesize(args, width=100):
    """Run separated problem, two-solution, and two-test stages per finite chunk."""
    if width < 1:
        raise ValueError("invalid chunk width")
    end = args.start + args.count
    for lower in range(args.start, end, width):
        for stage in ("problem", "solution", "audit"):
            part = argparse.Namespace(**vars(args))
            part.start, part.count = lower, min(width, end - lower)
            part.program_stage = stage
            part.judge = False
            print("chunk", lower, part.count, "program_" + stage, flush=True)
            if run(part):
                print("halted at", lower, flush=True)
                return


def synthesize_and_grade(args, width=200):
    """A finite pass over ranges. Both stages reserve against the same batch.

    A failed or budget-limited stage cannot fan out into more chunks.
    Reusing the original serials, seed and batch allows exact resumption.
    """
    if width < 1:
        raise ValueError("invalid chunk width")
    end = args.start + args.count
    for lower in range(args.start, end, width):
        for judge in (False, True):
            part = argparse.Namespace(**vars(args))
            part.start, part.count = lower, min(width, end - lower)
            part.judge = judge
            print("chunk", lower, part.count, "review" if judge else "dialogue", flush=True)
            if run(part):
                print("halted at", lower, flush=True)
                return


if __name__ == "__main__":
    main()
