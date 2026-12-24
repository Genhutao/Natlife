"""Cold restart and counterfactual browser runs in disposable, synthetic profiles only."""

import argparse
import io
import json
import multiprocessing as mp
import socket
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic

import torch

from .concept_train import ROOT
from .continual import digest
from .reactivation_browser import Session, sync_playwright


def run_service(sock, folder, stop, ready, choices, reference=False, moments=False):
    import asyncio

    import uvicorn

    from .dialogue_web import create_app

    server = uvicorn.Server(
        uvicorn.Config(
            create_app(
                port=sock.getsockname()[1],
                profiles=True,
                profile_folder=folder,
                journal=False,
                version="n1_attentive",
                associative=True,
                proactive=True,
                turn_taking=True,
                facts="n1_everyday",
                cast_view="n1_discourse_dual",
                theatre="n1_recipient",
                afterthought=True,
                stance="n1_polarity",
                floor_name="n1_participation",
                policy="n1_revisions",
                reflection=True,
                scope=True,
                growth=True,
                topic="n1_discourse_depth",
                citation=True,
                verbatim="n1_exactcontrast_scope",
                self_view="n1_social_subject",
                affective="n1_affective_temporal_situations",
                retention="n1_durability",
                imprint="n1_incremental",
                attention="n1_attention_budget",
                frames="n1_participant_frames_mix",
                resumption="n1_resumption_boundaries",
                quantities="n1_quantity_context",
                motives="role_continuity_joint75",
                motive_policy="n1_role_goal_policy",
                reinstatement="n1_reinstate",
                autonomy="n1_tempo",
                claims="n1_claims_scene",
                places="statement_source_spans",
                place_view="n1_place_view_ellipsis",
                situational="n1_situational_joint",
                citation_name="n1_citation_quoted",
                practical_v2=True,
                occasions=True,
                interaction=True,
                choices=choices,
                reference=reference,
                moments=moments,
                outcomes="n1_outcome_observed_edges",
            ),
            log_level="warning",
        )
    )

    def control():
        while not stop.wait(0.1):
            if server.started:
                ready.set()
        server.should_exit = True

    Thread(target=control, daemon=True).start()
    # A listener cannot be associated with two different Windows I/O
    # completion ports. Use a selector in both disposable workers.
    with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
        runner.run(server.serve(sockets=[sock]))


@contextmanager
def service(sock, folder, choices=False, reference=False, moments=False):
    ctx = mp.get_context("spawn")
    stop, ready = ctx.Event(), ctx.Event()
    p = ctx.Process(target=run_service, args=(sock, folder, stop, ready, choices, reference, moments))
    p.start()
    try:
        end = monotonic() + 185
        while not ready.wait(0.2):
            if not p.is_alive() or monotonic() > end:
                raise RuntimeError("temporary server unavailable")
        yield
    finally:
        stop.set()
        p.join(35)
        if p.is_alive():
            p.terminate()
            p.join(10)
        if p.exitcode != 0:
            raise RuntimeError(f"temporary service exit {p.exitcode}")


class ProfileSession(Session):
    def __init__(self, b, port, state=None, width=1100):
        self.ctx = b.new_context(storage_state=state, viewport={"width": width, "height": 850})
        p = self.page = self.ctx.new_page()
        self.events = []
        self.errors = []
        p.on("pageerror", lambda e: self.errors.append(str(e)))
        p.on(
            "websocket",
            lambda ws: ws.on("framereceived", lambda raw: self.events.append(json.loads(raw))),
        )
        p.goto(f"http://127.0.0.1:{port}/")
        self.entered = self.wait(lambda x: x["type"] == "profile", timeout=35)
        assert self.entered["profile"]["enabled"] and not p.is_checked("#journal")
        p.locator("#status:not(.off)").wait_for()
        p.uncheck("#auto")
        self.wait(lambda e: e["type"] == "auto" and not e["auto"])
        self.rows = []

    def action(self, q):
        if isinstance(q, int):
            n = len(self.events)
            self.page.fill("#days", str(q))
            self.page.click("#advance button")
            e = self.wait(lambda ev: ev["type"] == "day", n)
        else:
            e = self.say(q)
        assert e["profile"]["enabled"] and not e["profile"].get("failed")
        m = e["interaction"]
        op = e.get("operation") or {}
        self.rows.append(
            dict(
                query=q,
                reply=e.get("text", ""),
                sources=e.get("sources", []),
                action=op.get("action", op.get("angle")),
                executed=op.get("executed"),
                experience=op.get("experience"),
                feedback=m,
            )
        )
        print(self.rows[-1]["action"], m["days"], m["choice"], flush=True)
        return self.rows[-1]

    def finished(self):
        result = self.ctx.storage_state()
        self.close()
        self.ctx.close()
        return result


def fetch(db):
    with closing(sqlite3.connect(db)) as cn:
        rows = cn.execute("select payload from profiles").fetchall()
    assert len(rows) == 1
    return rows[0][0]


def change(db, source, sign):
    doc = torch.load(io.BytesIO(source), weights_only=True, map_location="cpu")
    assert len(doc["interaction"]) == 1
    role, w, settled, marks, recent, vote, refs = doc["interaction"][0]
    assert (
        role == "cat"
        and vote is None
        and settled == recent
        and w.shape == (1, 2, 8)
        and w.abs().sum() > 0
    )
    assert len(marks) == 3 and tuple(t for _, a, b in marks for t in (a, b)) == (2, 3, 4, 5, 6, 7)
    if sign == 0:
        w.zero_()
    elif sign == -1:
        w[:, 0].neg_()
    out = io.BytesIO()
    torch.save(doc, out)
    with closing(sqlite3.connect(db)) as cn, cn:
        assert cn.execute("update profiles set payload=?", (out.getvalue(),)).rowcount == 1


def exercise(folder, sock, b, choices=False, reference=False, moments=False):
    db = folder / "weights.sqlite3"
    port = sock.getsockname()[1]
    trials = {}
    with service(sock, folder, choices, reference, moments):
        s = ProfileSession(b, port)
        assert s.entered["profile"]["turn"] == 0
        s.action("演一只小猫")
        for i, (q, a) in enumerate(
            [
                ("23+7是多少", "我更喜欢你先逗逗我"),
                ("42加5是多少", "我喜欢你跟我开个小玩笑"),
                ("90减7是多少", "我更喜欢你调皮一点"),
            ]
        ):
            assert s.action(q)["executed"]
            y = s.action(a)
            assert y["action"] == "play" and y["feedback"]["pending"]
            m = s.action(1)["feedback"]
            assert m["days"] == i + 1 and m["choice"] == ("play" if i == 2 else "unknown")
        assert "3 天" in s.page.text_content("#interactionDates")
        assert "偶尔开玩笑" in s.page.text_content("#interactionWeights")
        trials["training"] = s.rows
        state = s.finished()
    frozen = fetch(db)
    # A different process sees only the profile. Each variant starts with identical
    # concept parameters, turn numbers, record provenance and calendar.
    with service(sock, folder, choices, reference, moments):
        for key, sign, preference in [
            ("cold", 1, "play"),
            ("erased_weights", 0, "unknown"),
            ("reversed", -1, "direct"),
        ]:
            change(db, frozen, sign)
            s = ProfileSession(b, port, state, width=412 if sign == -1 else 1100)
            assert s.entered["profile"]["turn"] == 7
            assert s.entered["interaction"]["choice"] == "unknown"
            m = s.action("演一只小猫")["feedback"]
            assert m["choice"] == preference and m["days"] == 3 and m["parameters"] == 16
            q = s.action("66+25是多少")
            assert q["action"] == ("tease" if sign == 1 else "answer")
            assert q["executed"] == (sign != 1)
            if sign == 1:
                assert q["experience"]["changed"] and set(range(2, 8)).issubset(q["sources"])
                assert "91" not in q["reply"]
                why = s.action("为什么不算")
                assert not why["executed"] and "66+25" in why["reply"]
                y = s.action("现在认真算")
                assert y["executed"] and "91" in y["reply"]
                assert "96" in s.action("那再加5")["reply"]
                assert s.action(24)["feedback"]["choice"] == "unknown"
                assert s.action("66+25是多少")["executed"]
                assert s.action(22)["feedback"]["parameters"] == 0
            else:
                assert "91" in q["reply"] and not set(range(2, 8)).intersection(q["sources"])
            trials[key] = s.rows
            s.finished()
        s = ProfileSession(b, port)
        assert s.entered["profile"]["turn"] == 0
        s.action("演一只小猫")
        assert s.action("66+25是多少")["executed"]
        for i in range(4):
            if i:
                s.action(f"{43 + i}+6是多少")
            y = s.action("我更喜欢你调皮一点")
            assert y["feedback"]["pending"]
        assert s.action(1)["feedback"]["days"] == 1
        assert s.action("66+25是多少")["executed"]
        trials["other_same_day"] = s.rows
        s.page.on("dialog", lambda x: x.accept())
        n = len(s.events)
        s.page.locator("#eraseProfile").evaluate("el=>el.click()")
        erased = s.wait(lambda e: e["type"] == "profile" and e.get("erased"), n)
        assert not erased["profile"]["enabled"] and erased["interaction"]["parameters"] == 0
        s.finished()
        fetch(db)
    return trials


def run(tag, choices=False, reference=False, moments=False):
    if not tag.isalnum():
        raise ValueError("bad run tag")
    out = ROOT / "results" / ("interaction_browser_" + tag + ".json")
    if out.exists():
        raise FileExistsError(out)
    with TemporaryDirectory(prefix="n1-synthetic-") as folder, socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(8)
        with sync_playwright() as pw:
            b = pw.chromium.launch()
            try:
                results = exercise(Path(folder), sock, b, choices, reference, moments)
            finally:
                b.close()
    report = dict(
        scope="Synthetic Chromium sessions, 2 server processes. Simulated day transitions. Raw input is never replayed to the restarted service. Zero and sign interventions use only disposable personal columns.",
        source=digest(Path(__file__)),
        trials=results,
        choices=choices,
        reference=reference,
        moments=moments,
        passed=True,
    )
    with out.open("x", encoding="utf8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print("OK", sum(map(len, results.values())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--choices", action="store_true")
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--moments", action="store_true")
    run(**vars(parser.parse_args()))
