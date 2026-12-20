"""Replay the training generators to identify exact and punctuation-only overlap.

The generator streams are independent of Torch. Only a pre-tokenization match
is relevant here; neither noise injected in training nor inference may see labels.
"""

import json
import random
import re
import unicodedata

from .concept_train import ROOT
from .turn_perception import contextual, expanded, make, sources

STAGES = {"n1_perception": make, "n1_expressive": expanded, "n1_resonance": contextual}


def normalized(text):
    key = re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())
    return key or text


def overlaps(version, questions):
    if version not in STAGES:
        raise ValueError("unknown perception checkpoint")
    questions = set(questions)
    forms = {normalized(q) for q in questions}
    seen = {s for rows in sources().values() for s in rows}
    exact = seen & questions
    near = forms & {normalized(q) for q in seen}
    totals = {}
    for name, make_sample in STAGES.items():
        meta = json.loads((ROOT / "results" / ("train_" + name + ".json")).read_text(encoding="utf8"))
        rng = random.Random(meta["seed"])
        unique = set()
        for _ in range(meta["observations"]):
            text = make_sample(rng)[0]
            if text in unique:
                continue
            unique.add(text)
            if text in questions:
                exact.add(text)
            key = normalized(text)
            if key in forms:
                near.add(key)
        totals[name] = dict(observations=meta["observations"], unique=len(unique))
        if name == version:
            break
    return exact, {q for q in questions if normalized(q) in near}, totals
