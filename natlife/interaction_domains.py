"""Counterfactual action-feedback audit, without private conversations.

Model outputs on public samples are unscored. We count how often an
unrelated utterance might be mistaken for an assessment. Explicitly annotated
sets remain separate from this distribution check.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from .concept_train import ROOT
from .continual import digest
from .interaction_boundary_fit import INCIDENTS, streams
from .interaction_compare import NOVEL, audit
from .interaction_object_audit import OUTSIDE
from .interaction_read import LIMIT, SCHEMA, Assessment, Evaluation, encode
from .interaction_read_audit import DEV
from .interaction_session import THRESHOLD

FILES = (
    "contexts",
    "conversation",
    "companion",
    "social_practice",
    "repair",
    "role_refine",
    "role_names",
    "repair_contrast",
    "companion_refine",
    "galaxy_mix",
    "scenes_refined",
    "reasoning",
    "teacher_extra",
    "social_refine",
    "skills_refine",
)


def norm(t):
    return "".join(c for c in t if c.isalnum()).lower()


def public_data():
    raw = {}
    for f in FILES:
        path = ROOT / "data" / (f + ".jsonl")
        with path.open(encoding="utf8") as handle:
            for line in handle:
                for message in json.loads(line).get("messages", ()):
                    if message.get("role") != "user":
                        continue
                    s = message.get("content")
                    if isinstance(s, str) and s.strip() and len(s) <= LIMIT and norm(s):
                        raw.setdefault(norm(s), s)
    return raw


def normalize(ev):
    return (
        " ".join([ev.scope, ev.kind, ev.feeling])
        if ev.valid() and ev.score >= THRESHOLD
        else "other none none"
    )


@torch.inference_mode()
def probes(net, seen):
    raw = public_data()
    lines = sorted([s for k, s in raw.items() if k not in seen], key=lambda t: (len(t), t))
    accepted = []
    for i in range(0, len(lines), 64):
        block = lines[i : i + 64]
        maxima = [p.softmax(-1).max(-1) for p in net(encode(block))]
        for j, s in enumerate(block):
            ev = Evaluation(
                *(k[p.indices[j].item()] for k, p in zip(SCHEMA, maxima, strict=True)),
                min(p.values[j].item() for p in maxima),
            )
            pred = normalize(ev)
            if pred != "other none none":
                if pred != normalize(net.read(s)):
                    raise AssertionError("batched reading differs")
                accepted.append(dict(text=s, predicted=pred))
    return dict(
        unique=len(raw),
        unseen=len(lines),
        accepted=len(accepted),
        by_type=dict(Counter(a["predicted"].split()[0] for a in accepted)),
        examples=accepted,
    )


def evaluate(net, data):
    seen = {norm(t) for (rows, hold), _ in data for t in rows if t not in hold}
    checks = {}
    for key, labels in [
        ("dev", DEV),
        ("transfer", NOVEL),
        ("other", {"other none none": OUTSIDE}),
        ("incident", {"other none none": INCIDENTS[:3]}),
    ]:
        rows = []
        for target, questions in labels.items():
            for q in questions:
                pred = normalize(net.read(q))
                rows.append(
                    dict(
                        text=q, expected=target, predicted=pred, hit=pred == target, seen=norm(q) in seen
                    )
                )
        checks[key] = dict(
            total=len(rows),
            passed=sum(x["hit"] for x in rows),
            overlap=sum(x["seen"] for x in rows),
            errors=[x for x in rows if not x["hit"]],
        )
    cross = probes(net, seen)
    print(checks, flush=True)
    print(
        "Unscored public probes", cross["unseen"], cross["accepted"], cross["examples"][:5], flush=True
    )
    results = [audit(net, d) for d, _ in data]
    print("Synthetic", [(q["matched"], q["total"], q["spurious"]) for q in results], flush=True)
    return dict(checks=checks, unscored=cross, generated=results)


def run(name):
    torch.set_num_threads(2)
    if name not in ("n1_interaction_boundary", "n1_interaction_subject"):
        raise ValueError(name)
    path = ROOT / "results" / ("audit_" + name + "_domains.json")
    if path.exists():
        raise FileExistsError(path)
    data = streams(943225)
    if name == "n1_interaction_subject":
        data = data[:-1]
    result = evaluate(Assessment.load(name), data)
    report = dict(
        scope="Development diagnostic. All probe sets influenced the design. Unscored utterances are public repository data, excluding normalized overlap with feedback training. Other Galaxy modules may have seen them.",
        source=digest(Path(__file__)),
        sha256=digest(ROOT / "adapters" / (name + ".pt")),
        files={k: digest(ROOT / "data" / (k + ".jsonl")) for k in FILES},
        threshold=THRESHOLD,
        **result,
    )
    with path.open("x", encoding="utf8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", nargs="?", default="n1_interaction_boundary")
    run(p.parse_args().name)
