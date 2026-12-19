"""Tests for expanded held-out context suite (云桥, up to 48 filler turns)."""

from __future__ import annotations

from natlife.context_eval_v2 import (
    FILLER_LONG, FACTS, FACTS_UPDATED, PROJECT_INTRO, PROJECT_INTRO_UPDATED, _make_memory,
    run_continuation,
)
from natlife.context_eval import _fact_score


def test_expanded_scenario_memory_and_update():
    mem = _make_memory()
    before = mem.retrieve("云桥项目预算多少？")["evidence_text"]
    assert "云桥" in before and "145,800" in before and "顾行" in before
    mem.replace_source("turn_1", PROJECT_INTRO_UPDATED,
                       cues=["云桥", "项目", "知识地图", "预算", "负责人", "评审"],
                       facts=FACTS_UPDATED,
                       concept={"gist": "云桥项目预算 152,300 元，负责人顾行，下周四评审。",
                                "cues": ["云桥", "项目", "预算"], "theme": "云桥"})
    after = mem.retrieve("云桥项目预算多少？")["evidence_text"]
    assert "152,300" in after and "145,800" not in after and "顾行" in after
    assert len(FILLER_LONG) == 48
    assert _fact_score("云桥，预算 145,800 元，顾行，下周四", [("项目", ["云桥"]), ("负责人", ["顾行"])])["score"] == 1.0


class _EchoClient:
    """Deterministic client that answers from the memory block or history."""

    def __init__(self) -> None:
        self.calls = 0

    def chat(self, messages, *, max_tokens=64):
        self.calls += 1
        blob = "\n".join(m["content"] for m in messages)
        parts = []
        if "云桥" in blob:
            parts.append("云桥")
        if "145,800" in blob:
            parts.append("145,800")
        if "152,300" in blob:
            parts.append("152,300")
        if "顾行" in blob:
            parts.append("顾行")
        if "下周四" in blob:
            parts.append("下周四")
        from natlife.context_eval import GenerationResult
        return GenerationResult(text="，".join(parts) or "不知道", prompt_tokens=10,
                                completion_tokens=5, latency_sec=0.01, raw={})


def test_expanded_continuation_runs_with_fake_client():
    res = run_continuation(_EchoClient(), "fake")
    patch = res["strategies"]["patch_memory"]
    assert patch["pass_rate"] == 1.0
    # sliding window cannot see the intro after 8 filler turns -> turn 7 fails
    assert res["strategies"]["sliding_window"]["queries"][-1]["passed"] is False
