"""Tests for the context acceptance harness (no GPU/model needed)."""

from __future__ import annotations

from natlife.context_eval import (
    FACTS, FACTS_UPDATED, FILLER, PROJECT_INTRO, PROJECT_INTRO_UPDATED, MemoryKeeper,
    _fact_score, _truncate_messages, build_messages,
)


def test_memory_keeper_update_replaces_stale_budget_and_concept():
    mem = MemoryKeeper()
    mem.ingest(PROJECT_INTRO, cues=["星桥", "项目", "预算", "负责人", "评审"], facts=FACTS,
               concept={"gist": "星桥项目预算 128,460 元，负责人周宁，下周五评审。",
                        "cues": ["星桥", "项目", "预算"], "theme": "星桥"})
    before = mem.retrieve("星桥项目预算多少？")["evidence_text"]
    assert "128,460" in before and "周宁" in before
    mem.replace_source("turn_1", PROJECT_INTRO_UPDATED,
                       cues=["星桥", "项目", "预算", "负责人", "评审"], facts=FACTS_UPDATED,
                       concept={"gist": "星桥项目预算 131,200 元，负责人周宁，下周五评审。",
                                "cues": ["星桥", "项目", "预算"], "theme": "星桥"})
    after = mem.retrieve("星桥项目预算多少？")["evidence_text"]
    assert "131,200" in after
    assert "128,460" not in after  # old source/claims/concept removed
    assert "周宁" in after


def test_build_messages_strategies_and_truncation():
    history = [m for i in range(6) for m in (
        {"role": "user", "content": f"u{i}"}, {"role": "assistant", "content": f"a{i}"})]
    mem = MemoryKeeper()
    mem.ingest(PROJECT_INTRO, cues=["星桥", "项目"], facts=FACTS)
    sw = build_messages("sliding_window", history, "q", mem)
    assert len([m for m in sw if m["role"] == "user"]) == 2  # last turn + query
    fl = build_messages("full_history_limited", history, "q", mem, char_budget=12)
    assert any(m["content"] == "q" for m in fl) and len(fl) < len(history) + 2
    fu = build_messages("full_history_unlimited", history, "q", mem)
    assert len(fu) == len(history) + 2
    pm = build_messages("patch_memory", history, "星桥项目预算", mem)
    assert "长期记忆摘要" in pm[0]["content"] and "128,460" in pm[0]["content"]
    assert len([m for m in pm if m["role"] == "user"]) == 2  # last turn + query
    # _truncate_messages keeps system and newest messages.
    msgs = [{"role": "system", "content": "sys"}] + history + [{"role": "user", "content": "q"}]
    trunc = _truncate_messages(msgs, 10)
    assert trunc[0]["content"] == "sys" and trunc[-1]["content"] == "q"


def test_fact_score_and_filler_bank():
    score = _fact_score("项目是星桥，预算 128,460 元，负责人周宁，下周五评审。",
                        [("项目", ["星桥"]), ("预算", ["128,460"]), ("负责人", ["周宁"]),
                         ("评审", ["周五"])])
    assert score["score"] == 1.0 and all(score["hits"].values())
    partial = _fact_score("预算是 128,460 元", [("项目", ["星桥"]), ("预算", ["128,460"])])
    assert partial["score"] == 0.5
    assert len(FILLER) >= 24
    assert all(u and a for u, a in FILLER)
