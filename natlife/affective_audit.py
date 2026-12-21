"""Audit natural speech, state interventions and exact wording overlap without a live service."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import torch

from .affective_blind import CASES
from .affective_memory import AffectiveMemory
from .concept_train import ROOT
from .continual import digest
from .stance import Empathy

BLIND_SHA = "0b8cbe53158885d539a1c5e54fdef94475029eaf1685171404d9eacf4ae0d8e5"


def overlap(material, model_names):
    queries = {
        sha256(text.encode("utf8")).digest(): text
        for dialogue in material.values()
        for text, *_ in dialogue
        if text
    }
    hits = set()
    for name in model_names:
        source = ROOT / "adapters" / (name + ".examples")
        report = json.loads(
            (ROOT / "results" / ("affective_train_" + name + ".json")).read_text(encoding="utf8")
        )
        if digest(source) != report["ledger"]:
            raise ValueError("training examples changed")
        data = source.read_bytes()
        hits.update(
            queries[digest_] for i in range(0, len(data), 32) if (digest_ := data[i : i + 32]) in queries
        )
    return hits


def replay(model, material, ablate="", detail=False, baseline=None, seen=()):
    stats = Counter()
    turns = []
    for case, test in material.items():
        state = None
        turn = 0
        day = 1
        clean = True
        for text, act, me, peer in test:
            if text is None:
                day += 1
                continue
            turn += 1
            state, d = model.step(state, text, turn, day, ablate=ablate)
            action = d.action if d.active else "pass"
            reply = d.realize(variant=turn % 3) if detail else ""
            hit = bool(action == act)
            views = (d.user == me, d.peer == peer)
            complete = bool(hit and all(views))
            valid = all(0 < n <= turn for n in d.sources)
            clean = clean and complete
            stats.update(
                n=1,
                user=int(views[0]),
                peer=int(views[1]),
                action=int(hit),
                joint=int(complete),
                pass_expected=int(act == "pass"),
                spurious=int(act == "pass" and action != "pass"),
                source_oob=int(not valid),
            )
            if text not in seen:
                stats.update(unseen=1, unseen_joint=int(complete))
            if act in ("ask_self", "ask_other", "compare", "clarify"):
                stats.update(queries=1, query_action=int(hit), query_joint=int(complete))
            if act in ("listen", "advice", "silence"):
                stats.update(floor=1, floor_action=int(hit))
            if detail:
                if action != "pass" and not reply:
                    stats.update(no_voice=1)
                prior = baseline.sense(text) if baseline else None
                turns.append(
                    dict(
                        case=case,
                        turn=turn,
                        day=day,
                        text=text,
                        expected=dict(action=act, user=me, peer=peer),
                        effective=action,
                        read=d.metrics(),
                        reply=reply,
                        joint=complete,
                        overlap=text in seen,
                        previous=vars(prior) if prior else None,
                    )
                )
        stats.update(dialogues=1, clean=int(clean))
    return dict(stats), turns


def audit(
    name="n1_affective",
    parents=(),
    cases=CASES,
    tag="blind",
    expected=BLIND_SHA,
    origin="affective_blind.py",
):
    torch.set_num_threads(1)
    checkpoint = ROOT / "adapters" / (name + ".pt")
    before = digest(checkpoint)
    if digest(ROOT / origin) != expected:
        raise ValueError("independent split changed")
    model = AffectiveMemory.load(name)
    seen = overlap(cases, (*parents, name))
    stats, turns = replay(model, cases, detail=True, baseline=Empathy.load("n1_polarity"), seen=seen)
    print(tag, stats, flush=True)
    ablations = {}
    for variant in ("history", "time", "speaker", "preference"):
        scores, rows = replay(model, cases, variant, True, seen=seen)
        scores.update(
            lost=sum(a["joint"] and not b["joint"] for a, b in zip(turns, rows, strict=True)),
            gained=sum(b["joint"] and not a["joint"] for a, b in zip(turns, rows, strict=True)),
        )
        ablations[variant] = scores
        print(variant, scores["action"], scores["joint"], scores["lost"], scores["gained"], flush=True)
    if digest(checkpoint) != before:
        raise ValueError("checkpoint changed")
    result = dict(
        name=name,
        sha256=before,
        voice=digest(ROOT / "adapters/n1_affective_voice.pt"),
        frozen=expected,
        source=digest(Path(__file__)),
        model_source=digest(ROOT / "affective_memory.py"),
        stats=stats,
        ablation=ablations,
        scope="Original authored episodes. Pass includes abstained actions. Joint requires both participant slots and effective action. Overlap checks exact text against this training stage and named parents only. Renderer fit is measured separately. No claim of subjective feeling or broad competence.",
        turns=turns,
    )
    (ROOT / "results" / ("affective_" + tag + "_" + name + ".json")).write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    for row in turns:
        if not row["joint"]:
            print(
                row["case"],
                row["turn"],
                "/".join(row["expected"].values()),
                "->",
                row["effective"],
                row["read"]["user"],
                row["read"]["peer"],
                row["read"]["confidence"],
            )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="n1_affective")
    p.add_argument("--parents", nargs="*", default=[])
    audit(**vars(p.parse_args()))
