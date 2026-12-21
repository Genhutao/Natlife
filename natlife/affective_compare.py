"""Report transfer beyond the generated curriculum, including cost to prior N1 stance."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from .affective_audit import audit
from .affective_memory import AffectiveMemory
from .affective_transfer import CASES
from .concept_train import ROOT
from .continual import digest
from .social_read import SocialRead
from .stance import Empathy
from .stance_probes import PROBES

FRESH_SHA = "9dfa20b2d69ee154fbc1ad5acbee6288a9292e632f9aee2a6ccf97aaf51161d7"


@torch.inference_mode()
def prior_check(name):
    original = Empathy.load("n1_polarity")
    network = AffectiveMemory.load(name)
    summary = Counter()
    broken = []
    rows = []
    for q in PROBES:
        prior = SocialRead.infer(original, q.text)
        _, decision = network.step(None, q.text, 1, 1)
        after = decision.project(prior)
        m0 = prior.metrics()
        m1 = after.metrics()
        gold = (q.mood, q.intent, q.owner)
        base = (m0["feeling"], m0["request"], m0["owner"])
        new = (m1["feeling"], m1["request"], m1["owner"])
        summary.update(
            total=1,
            active=int(decision.active),
            prior_exact=int(base == gold),
            post_exact=int(new == gold),
            improved=int(new == gold and base != gold),
            lost=int(base == gold and new != gold),
        )
        rows.append(
            dict(
                key=q.key,
                expected=gold,
                prior=base,
                new=new,
                action=decision.action,
                confidence=round(decision.confidence, 5),
            )
        )
        if base == gold and new != gold:
            broken.append((q.key, decision.action, base, new))
    report = dict(
        weights=digest(ROOT / "adapters" / (name + ".pt")),
        prior=digest(ROOT / "adapters" / "n1_polarity.pt"),
        source=digest(Path(__file__)),
        data=digest(ROOT / "stance_probes.py"),
        stats=dict(summary),
        rows=rows,
        scope="Existing single-turn mood+request+owner test. The recurrent model has additional labels and no per-person named entities. This audit measures conversion to the old seven moods only.",
    )
    print("prior", dict(summary), flush=True)
    print("lost examples", broken[:6], flush=True)
    (ROOT / "results" / ("affective_prior_" + name + ".json")).write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )


def compare(name):
    parents = [] if name == "n1_affective" else ["n1_affective"]
    if parents:
        audit(name, parents=parents)
    audit(
        name,
        parents=parents,
        cases=CASES,
        tag="transfer",
        expected=FRESH_SHA,
        origin="affective_transfer.py",
    )
    prior_check(name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="n1_affective_v2")
    compare(**vars(p.parse_args()))
