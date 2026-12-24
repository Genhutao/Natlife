"""Supervision for reference binding. Only learned parameters are used in conversation."""

from itertools import product

from .relationship import EMPTY, IGNORE


def judge(owner, target, tone, form):
    if target == "ambiguous":
        return "relation_clarify"
    if target == "both":
        return "both_regard"
    if owner == "other" or target == "other":
        return "peer_regard"
    if owner == "generic":
        return "kind_concept"
    if owner == "user":
        if target != "user":
            return "care_other"
        if form == "state":
            return "user_hurt" if tone == "cold" else "user_kind"
        if form == "how":
            return "user_how"
        return "user_regard"
    if target == "user":
        return {"why": "care_why", "brief": "care_short"}.get(form, "care_you")
    return {
        "why": "self_why",
        "how": "self_how",
        "opinion": "self_describe",
        "trait": "self_what",
        "rephrase": "self_rephrase",
        "brief": "self_short",
    }.get(form, "self_judge" if tone == "cold" else "self_regard")


def resolve(slots, old):
    form, owner, target, tone = slots
    if form == "pass":
        return IGNORE
    linked = "inherit" in slots or form in ("unclear", "switch", "which", "brief", "rephrase")
    if linked and old == EMPTY:
        return IGNORE
    a, b, polarity = old
    if owner == "inherit":
        owner = a
    if target == "reflexive":
        target = owner
    if target == "inherit":
        target = b
    if tone == "inherit":
        tone = polarity
    if form == "unclear":
        if (a, b) == ("agent", "agent"):
            target = "ambiguous"
        else:
            return IGNORE
    if linked and b == "ambiguous" and form not in ("repair", "switch", "which"):
        return IGNORE
    if linked and form in ("why", "rephrase", "brief") and owner != "agent":
        return IGNORE
    if linked and form == "why" and target not in ("agent", "user"):
        return IGNORE
    angle = judge(owner, target, tone, form)
    return (angle, owner, target, tone, "linked" if linked else "direct")


def histories():
    return [EMPTY] + [
        (a, b, s)
        for a, b, s in product(
            ("agent", "user", "other", "generic"),
            ("agent", "user", "other", "both", "ambiguous", "generic"),
            ("warm", "cold"),
        )
        if (a == "generic" and b == "generic")
        or (a == "agent" and b != "generic")
        or (a in ("other", "user") and b in ("other", "user", "agent"))
    ]
