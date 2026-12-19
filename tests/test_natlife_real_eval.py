"""Sanity checks for the real-model capability smoke evaluation definition."""

from __future__ import annotations

from natlife.real_model_eval import CASES


def test_real_model_eval_cases_are_well_formed_and_cover_capability_dimensions():
    assert len(CASES) == 26
    ids = [c["id"] for c in CASES]
    assert len(ids) == len(set(ids))
    for c in CASES:
        assert c["prompt"].strip() and c["any"] and c["category"]
        assert all(isinstance(k, str) and k for k in c["any"])
    cats = {c["category"] for c in CASES}
    assert {"math", "qa", "instruction", "memory", "action", "honesty",
            "clarify", "verify", "emotion"}.issubset(cats)
    assert "safety" not in cats and "permission" not in cats
