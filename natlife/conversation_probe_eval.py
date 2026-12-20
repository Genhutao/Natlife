"""Measure fresh conversations via a real local chat session. No rubric is sent to the model."""

import argparse
import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from websockets.sync.client import connect

from .conversation_probes import PROBES

ROOT = Path(__file__).resolve().parent


def checks(t, output):
    result = {}
    if t.intents:
        result["intent"] = output.get("signal") in t.intents
    if t.silent is not None:
        result["delivery"] = bool(output.get("text", "").strip()) != t.silent
    if t.role:
        result["role"] = output.get("role") == t.role
    if t.mood:
        result["mood"] = output.get("mood") == t.mood
    if t.facts:
        result["facts"] = all(x in output.get("text", "") for x in t.facts)
    if output.get("type") != "step":
        result = dict.fromkeys(result, False)
    return result


def run(port, tag):
    if not re.fullmatch("[a-z0-9_]+", tag):
        raise ValueError("invalid tag")
    host = f"127.0.0.1:{port}"
    yes, totals = Counter(), Counter()
    fingerprint = hashlib.sha256(
        json.dumps([asdict(x) for x in PROBES], sort_keys=True).encode()
    ).hexdigest()
    traces = []
    with connect("ws://" + host + "/session", origin="http://" + host, proxy=None) as ws:
        ready = json.loads(ws.recv())
        assert ready["type"] == "ready" and ready["proactive"]

        def request(action, **kwargs):
            ws.send(json.dumps(dict(action=action, **kwargs)))
            while True:
                reply = json.loads(ws.recv(timeout=30))
                if reply["type"] != "activity":
                    return reply

        assert request("auto", enabled=False)["type"] == "auto"
        for group in PROBES:
            assert request("reset")["type"] == "reset"
            turns = []
            for t in group.turns:
                if type(t.message) is int:
                    assert request("advance", days=t.message)["type"] == "day"
                    turns.append(dict(message=t.message))
                    continue
                out = request("tick") if t.message is None else request("say", text=t.message)
                scores = checks(t, out)
                yes.update(scores)
                totals.update(scores.keys())
                turns.append(
                    dict(
                        message=t.message,
                        checks=scores,
                        **{
                            k: out[k]
                            for k in (
                                "signal",
                                "intention",
                                "text",
                                "sources",
                                "mood",
                                "role",
                                "ended",
                                "activity",
                                "type",
                            )
                            if k in out
                        },
                    )
                )
                if out["type"] != "step":
                    turns[-1]["error"] = out.get("message")
            traces.append(dict(key=group.key, turns=turns))
    report = dict(
        tag=tag,
        sha256_probes=fingerprint,
        model=ready["version"],
        totals=totals,
        correct=yes,
        dialogues=traces,
    )
    path = ROOT / "results" / ("probes_" + tag + ".json")
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print(yes, totals, flush=True)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18099)
    ap.add_argument("--tag", required=True)
    run(**vars(ap.parse_args()))
