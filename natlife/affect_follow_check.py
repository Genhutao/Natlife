"""Local speech and conversation replay. No browser, socket or real profile."""

import argparse
import json
from dataclasses import replace
from random import Random
from types import SimpleNamespace

import torch

from .affect_follow import NAME, Reader, accept, propose
from .affect_follow_eval import CASES, SOURCES, evaluate, key
from .affect_follow_fit import ban, rows
from .affect_follow_transfer import REPHRASE, checks
from .affective_temporal import TemporalAffect
from .concept_train import ROOT
from .continual import digest
from .impulse_session import Flow, read
from .reception_session import marker
from .reception_source import SourceReader
from .turn_link import Listener
from .verbatim import Tape
from .word_inquiry import Inquiry

DAY = 99
TIME = 5.0
BASE = "我今天情绪不太对"
QUESTION = "我在说我自己，你刚刚问了什么？"


def system(name):
    a = TemporalAffect.load("n1_affective_temporal_situations")
    a.base = SourceReader.trained(a, "n1_affective_reception_questions")
    return SimpleNamespace(
        affective=a,
        affect_follow=Reader.load(name),
        turn_link=Listener.load(),
        reception=a.base,
        inquiry=Inquiry.load(),
    )


def conversation(net, report=BASE, reply=SOURCES[0][0], mood="sad", role="none"):
    c = SimpleNamespace(
        turn=1, active_role=role, floor_action="pass", system=net, witness=None, affect_follow_trace=None
    )
    c.affect_trace, d = net.affective.step(None, report, 1, DAY)
    out = dict(
        text=reply,
        style=mood,
        intention=mood,
        signal=mood,
        ended=True,
        outgoing=bool(reply),
        role=role,
        sources=[1],
        affective=d.metrics(),
    )
    # Simulate the accepted reply, using the same live addressing, affect memory,
    # delivery marker, and utterance buffer as the full application.
    context = replace(read(c, DAY, out), delivery=marker(out))
    c.live_flow = replace(Flow.start(TIME), context=context)
    c.tape = Tape().record(report, reply, DAY, c.turn)
    return c


def respond(c, text, now, variant=0):
    candidate = propose(c, text, DAY, variant, now)
    if candidate is None:
        return
    c.turn += 1
    c.witness = candidate.witness
    out = dict(
        text=candidate.text,
        operation=candidate.report(),
        style="word_use",
        ended=True,
        role=c.active_role,
        outgoing=True,
        intention="word_use",
        sources=candidate.sources,
    )
    c.affect_follow_trace = accept(c, out, DAY, now)
    c.tape = c.tape.record(text, candidate.text, DAY, c.turn)
    c.live_flow = replace(
        c.live_flow, context=replace(read(c, DAY, out), delivery=marker(out)), heard=now, said=now
    )
    return dict(text=text, line=candidate.text, report=candidate.report(), sources=candidate.sources)


def replay(net):
    c = conversation(net)
    first = respond(c, "？", 6.0, 1)
    next_reply = respond(c, QUESTION, 7.0, 2)
    trials = []
    for text, expected in CASES:
        c = conversation(net)
        result = respond(c, text, 6.0, 1)
        actual = result["report"]["move"] if result else "defer"
        expected = expected if expected in ("doubt", "repair", "comfort", "readback") else "defer"
        trials.append(
            dict(text=text, expected=expected, actual=actual, response=result, ok=expected == actual)
        )
    return dict(
        first=first,
        readback=next_reply,
        checks=trials,
        passed=sum(i["ok"] for i in trials),
        total=len(trials),
    )


def run(name, save):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    net = system(name)
    meta = json.loads((ROOT / "results" / ("train_" + name + ".json")).read_text("utf8"))
    if meta["sha256"] != digest(ROOT / "adapters" / (name + ".pt")):
        raise RuntimeError("weight digest mismatch")
    seen, denied = set(), ban(False)
    evidence = {}
    for parent, expected in meta.get("parents", {name: meta["sha256"]}).items():
        source = json.loads((ROOT / "results" / ("train_" + parent + ".json")).read_text("utf8"))
        if source["sha256"] != expected or digest(ROOT / "adapters" / (parent + ".pt")) != expected:
            raise RuntimeError("parent digest mismatch")
        r = Random(source["seed"])
        expanded = source.get("expanded", False)
        skipped, used = ban(expanded), set()
        for _ in range(source["steps"]):
            for text, _, span in rows(r, source["batch"], skipped, expanded):
                used.add(key(text))
                if span and key(text[span[0] : span[1] + 1]) in skipped:
                    raise RuntimeError("held-out source span leaked")
        if len(used) != source["unique"] or used & skipped:
            raise RuntimeError("generator replay mismatch")
        evidence[parent] = {"unique": len(used), "overlap": sorted(used & skipped)}
        seen.update(used)
    measures = evaluate(net.affect_follow)
    result = replay(net)
    transfer = checks(net)
    collisions = sorted(seen & {key(text) for text, _ in REPHRASE})
    print("transfer", sum(row["ok"] for row in transfer), len(transfer), "rephrase overlaps", collisions)
    for row in transfer:
        if not row["ok"]:
            print(row)
    print("direct", measures["ok"], measures["total"], "replay", result["passed"], result["total"])
    print(result["first"], result["readback"])
    for row in result["checks"]:
        if not row["ok"]:
            print(row)
    if save:
        with (ROOT / "results" / ("check_" + name + ".json")).open("x", encoding="utf8") as f:
            json.dump(
                dict(
                    name=name,
                    sha256=meta["sha256"],
                    unique=len(seen),
                    overlap=sorted(seen & denied),
                    generators=evidence,
                    transfer=transfer,
                    rephrase_overlap=collisions,
                    isolated=result,
                    direct=measures,
                ),
                f,
                ensure_ascii=False,
                indent=2,
            )
            f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", nargs="?", default=NAME)
    parser.add_argument("--save", action="store_true")
    run(**vars(parser.parse_args()))
