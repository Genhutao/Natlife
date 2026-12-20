"""Replay the training generators to identify exact and punctuation-only overlap.

The generator streams are independent of Torch. Only a pre-tokenization match
is relevant here; neither noise injected in training nor inference may see labels.
"""

import json
import random
import re
import unicodedata

from .affect_data import stream
from .coherence_train import stream as mix_stream
from .coherence_train import tune_stream
from .concept_train import ROOT
from .speaker_data import stream as speaker_stream
from .turn_perception import contextual, expanded, make, sources

STAGES = {
    "n1_perception": make,
    "n1_expressive": expanded,
    "n1_resonance": contextual,
    "n1_attuned": stream,
    "n1_coherence": mix_stream,
    "n1_speaker": speaker_stream,
    "n1_attentive": tune_stream,
}


def normalized(text):
    key = re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())
    return key or text


def overlaps(version, questions, links=False):
    if version not in STAGES:
        raise ValueError("unknown perception checkpoint")
    questions = set(questions)
    forms = {normalized(q) for q in questions}
    seen = {s for rows in sources().values() for s in rows}
    exact = seen & questions
    near = forms & {normalized(q) for q in seen}
    totals = {}
    for name, make_sample in STAGES.items():
        if name == "n1_coherence" and version != "n1_coherence":
            continue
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
    if links:
        from .link_data import example
        from .link_dialogue_data import sample
        from .link_grounding import grounded
        from .link_refinement import refine
        from .link_variation import contrast

        for name, generator in (
            ("n1_link", example),
            ("n1_bridge", contrast),
            ("n1_calendar_route", grounded),
            ("n1_social_link", sample),
            ("n1_focused_link", refine),
        ):
            meta = json.loads(
                (ROOT / "results" / ("train_" + name + ".json")).read_text(encoding="utf8")
            )
            rng = random.Random(meta["seed"])
            unique = {generator(rng).text for _ in range(meta["rows"])}
            exact |= unique & questions
            near |= {normalized(q) for q in unique} & forms
            totals[name] = dict(observations=meta["rows"], unique=len(unique))
    return exact, {q for q in questions if normalized(q) in near}, totals
