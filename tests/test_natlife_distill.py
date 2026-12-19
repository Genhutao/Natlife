"""Tests for expanded distillation data builder (no teacher/network)."""

from __future__ import annotations

from natlife.distill import (
    ALL_PROJECTS, CAPABILITY_PROMPTS, CAPABILITY_TARGETS, PERSONA_TARGETS,
    build_training_messages, project_memory,
)


def test_expanded_dataset_covers_projects_capabilities_and_held_out_split():
    items = build_training_messages("expanded")
    assert len(items) > 450
    projects = {i["meta"]["project"] for i in items}
    assert len(ALL_PROJECTS) >= 20
    # Eval entities must not be in training projects.
    assert "星桥" not in projects and "云桥" not in projects
    assert {"capability", "general"}.issubset(projects)
    caps = [i for i in items if i["meta"]["project"] == "capability"]
    assert len(caps) == len(CAPABILITY_PROMPTS)
    cats = {i["meta"]["category"] for i in caps}
    assert {"math", "qa", "instruction", "memory", "action", "honesty",
            "clarify", "verify", "emotion", "translation", "summarize", "reason"}.issubset(cats)
    # Every curated action target is present in the builder.
    for q, target in CAPABILITY_TARGETS.items():
        assert any(i["messages"][-1]["content"] == q for i in items)
        assert target
    # Identity fallbacks exist; persona/emotion extra prompts included.
    assert "你是谁？" in PERSONA_TARGETS and "你是AI吗？" in PERSONA_TARGETS
    assert any(i["messages"][-1]["content"] == "你今天过得怎么样？" for i in items)


def test_project_memory_includes_preference_and_update():
    p = ALL_PROJECTS[0]
    before = project_memory(p)
    after = project_memory(p, updated=True)
    assert p["budget"] in before and p["pref"] in before
    assert p["updated"] in after and p["budget"] not in after
