"""Measure actual turns without sending rubric, persona instructions or prior text from client."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from websockets.sync.client import connect

from .continual import digest
from .identity_probes import PROBES

ROOT = Path(__file__).parent


def checks(output, expected, want, avoid):
    text = output.get("text", "")
    checks = {}
    if expected:
        checks["role"] = output.get("role") == expected
    if want:
        checks["mentions"] = any(a in text for a in want)
    if avoid:
        checks["not_mixed"] = bool(text) and not any(a in text for a in avoid)
    if want or avoid:
        checks["wording"] = checks.get("mentions", True) and checks.get("not_mixed", True)
    checks["completed"] = output.get("type") == "step" and output.get("ended") is True
    checks["joint"] = all(checks.values())
    return checks


def run(port, tag):
    if not re.fullmatch("[a-z0-9_]+", tag):
        raise ValueError("invalid tag")
    host = f"127.0.0.1:{port}"
    yes, totals = Counter(), Counter()
    groups = []
    with connect("ws://" + host + "/session", origin="http://" + host, proxy=None) as ws:
        ready = json.loads(ws.recv())
        assert ready["type"] == "ready" and ready["proactive"]

        def req(action, **kwargs):
            ws.send(json.dumps(dict(action=action, **kwargs)))
            while True:
                data = json.loads(ws.recv(timeout=45))
                if data["type"] != "activity":
                    return data

        assert req("auto", enabled=False)["type"] == "auto"
        for key, rows in PROBES:
            assert req("reset")["type"] == "reset"
            turns = []
            for text, role, want, avoid in rows:
                reply = req("say", text=text)
                flags = checks(reply, role, want, avoid)
                yes.update(flags)
                totals.update(flags.keys())
                turns.append(
                    dict(
                        input=text,
                        checks=flags,
                        **{k: reply.get(k) for k in ("text", "role", "signal", "scene", "sources")},
                    )
                )
            groups.append(
                dict(key=key, turns=turns, passed=all(row["checks"]["joint"] for row in turns))
            )
    print(yes, totals, sum(g["passed"] for g in groups), len(groups), flush=True)
    report = dict(
        tag=tag,
        model=ready["version"],
        theatre=ready.get("theatre"),
        facts=ready.get("facts"),
        sha256=digest(ROOT / "identity_probes.py"),
        correct=yes,
        totals=totals,
        dialogues=groups,
    )
    (ROOT / "results" / ("identity_" + tag + ".json")).write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--tag", required=True)
    run(**vars(ap.parse_args()))
