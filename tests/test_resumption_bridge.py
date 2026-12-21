"""Current emotional questions can coexist with a narrow social disagreement."""

from dataclasses import replace
from types import SimpleNamespace

from natlife.affective_bridge import eligible
from natlife.affective_memory import AffectDecision


def recorded():
    return AffectDecision(
        "ask_self",
        "nervous",
        "sad",
        "open",
        (4,),
        0.999,
        "ask_self",
        ("retain", "retain", "clear"),
        (0.99, 0.002, 0.002),
    )


def test_grounded_retrieval_survives_broad_disagreement():
    query = recorded()
    output = {"social": {"request": "deny"}, "role": "none"}
    assert eligible(query, output, None, "deny")
    assert eligible(
        replace(query, action="compare", request="compare", sources=(4, 1), salience=(0.99, 0.99, 0)),
        output,
        None,
        "deny",
    )
    assert eligible(
        replace(query, action="ask_other", request="ask_other", sources=(1,), salience=(0.01, 0.99, 0)),
        output,
        None,
        "deny",
    )


def test_unverified_disagreement_keeps_its_turn():
    query = recorded()
    output = {"social": {"request": "deny"}, "role": "none"}
    for proposal in [
        replace(query, sources=()),
        replace(query, confidence=0.81),
        replace(query, action="clarify"),
        replace(query, change=("current", "retain", "clear")),
        replace(query, action="ask_other"),
        replace(query, salience=(0.02, 0.99, 0.02)),
        replace(query, action="empathize", request="plain"),
        replace(query, user="unknown"),
        replace(query, change=("copy", "retain", "clear")),
    ]:
        assert not eligible(proposal, output, None, "deny"), proposal
    assert not eligible(query, dict(output, role="cat"), None, "deny")
    assert not eligible(query, output, None, "pause")
    assert not eligible(
        query, output, SimpleNamespace(response=SimpleNamespace(evidence="fact")), "deny"
    )
    for req in ("companion", "affection", "binary", "correct"):
        assert not eligible(query, {"social": {"request": req}}, None, req)
