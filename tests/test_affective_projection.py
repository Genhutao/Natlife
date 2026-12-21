"""The recurrent head cannot erase independent evidence outside its act vocabulary."""

from dataclasses import replace

import torch
from torch.nn import functional as F

from natlife.affective_memory import AffectDecision
from natlife.dialogue_state import MOODS
from natlife.social_read import SocialRead
from natlife.stance import INTENTS, OWNERS


def vector(names, name):
    return F.one_hot(torch.tensor([names.index(name)]), len(names)).float()


def active():
    return AffectDecision(
        "listen",
        "unknown",
        "unknown",
        "listen",
        (2,),
        0.97,
        "listen",
        ("clear", "clear", "current"),
        (0.001, 0.001, 0.999),
    )


def test_neutral_does_not_erase_other_intents():
    event = active()
    prior = SocialRead(vector(MOODS, "happy"), vector(INTENTS, "companion"), vector(OWNERS, "self"))
    merged = event.project(prior)
    for a, b in zip(
        (prior.request, prior.owner, prior.feeling),
        (merged.request, merged.owner, merged.feeling),
        strict=True,
    ):
        torch.testing.assert_close(a, b)
    updated = replace(event, user="angry", change=("current", "clear", "current"))
    assert updated.project(prior).metrics() == prior.metrics()


def test_overlapping_requests_redistribute_probability():
    event = active()
    prior = SocialRead(
        vector(MOODS, "happy"),
        0.16 * vector(INTENTS, "companion") + 0.84 * vector(INTENTS, "plain"),
        vector(OWNERS, "self"),
    )
    out = event.project(prior)
    torch.testing.assert_close(
        out.request, 0.16 * vector(INTENTS, "companion") + 0.84 * vector(INTENTS, "listen")
    )
    torch.testing.assert_close(out.feeling, prior.feeling)
    assert out.metrics()["owner"] == "self"
    assert out.metrics()["request"] == "listen"
    assert out.metrics()["feeling"] == "happy"
