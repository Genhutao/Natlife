"""Vision-closure tests: anchor + self-model + emotion + patch memory -> state/context."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace

import pytest
import torch

from fusion.anchor import write_anchor
from fusion.patch_memory import PatchMemory, PatchStore
from fusion.state import Preference, Task, WorldState
from natlife.adapters import PatchMemoryBridge
from natlife.emotion import NatlifeEmotion
from natlife.model import NatlifeConfig, NatlifeModel, load_bytebpe_tokenizer
from natlife.personal_state import (
    PersonalStateAssembler, PersonalStateConfig, anchor_features, build_self_model,
    compose_personal_state, self_model_features,
)


def make_anchor(tmp_path):
    return write_anchor(tmp_path / "anchor.json")


def make_world_and_model(anchor):
    task = Task(
        task_id="t1", goal_id="g1", title="核对预算表", success_criteria="确认到第 37 行",
        confirmed={"step1": "核对到第 36 行"}, next_step={"id": "step2", "title": "核对第 37 行"},
    )
    ws = WorldState(
        scope="personal", anchor_version=anchor.version, mainline="预算表核对",
        phase="executing", state_as_of="2026-12-19T09:00:00+00:00",
        goals={"g1": {"goal_id": "g1", "title": "核对预算表", "status": "active"}},
        tasks={"t1": task},
        preferences=[Preference(preference_id="p1", scope="global", text="先核验再下结论")],
    )
    return ws, task, build_self_model(ws, anchor, task)


def make_memory():
    mem = PatchMemory(PatchStore(":memory:"))
    mem.remember_episode(
        scope="personal", gist="昨天核对了预算表，确认到第 36 行",
        details=[{"content": "金额为 128,460 元"}], cues=["预算表", "核对"],
        source_refs=["budget_table"], theme="预算表")
    bridge = PatchMemoryBridge(mem, max_items=2, max_chars=160)
    return mem, bridge


def test_anchor_is_readonly_stable_and_self_model_has_vision_fields(tmp_path):
    anchor = make_anchor(tmp_path)
    before = (tmp_path / "anchor.json").read_bytes()
    ws, task, sm = make_world_and_model(anchor)
    assert sm["goal_stack"] and sm["goal_stack"][0]["title"] == "核对预算表"
    assert sm["goal_stack"][0]["confirmed_steps"] == ["step1"]
    assert "capability_bounds" in sm and "tools" in sm["capability_bounds"]
    assert sm["preference_refs"] and sm["preference_refs"][0]["text"] == "先核验再下结论"
    assert sm["confidence"] and "evidence_status" in sm["confidence"][0]
    # Anchor is frozen and the authoritative file is untouched by projection.
    with pytest.raises(FrozenInstanceError):
        anchor.version = "mutated"  # type: ignore[misc]
    assert (tmp_path / "anchor.json").read_bytes() == before
    assert anchor.digest == anchor.digest

    a0 = anchor_features(anchor)
    a1 = anchor_features(anchor)
    assert torch.equal(a0, a1) and a0.shape == (4,)
    assert not torch.equal(anchor_features(anchor), anchor_features(replace(anchor, digest="other")))
    f0 = self_model_features(sm, anchor=anchor)
    assert f0.shape == (8,) and torch.isfinite(f0).all()
    # Self-model changes (goal progress / preference) change features; anchor stable.
    ws2 = WorldState.from_dict(ws.to_dict())
    ws2.tasks["t1"].confirmed["step2"] = "核对到第 37 行"
    ws2.preferences.append(Preference(preference_id="p2", scope="global", text="回复保持简洁"))
    sm2 = build_self_model(ws2, anchor, ws2.tasks["t1"])
    assert not torch.equal(f0, self_model_features(sm2, anchor=anchor))
    assert torch.equal(anchor_features(anchor), a0)
    # Different anchor version/digest changes anchor features.
    assert not torch.equal(a0, anchor_features(replace(anchor, version="anchor-v2", digest="d2")))


def test_personal_state_assembly_and_bounded_context(tmp_path):
    tok = load_bytebpe_tokenizer()
    anchor = make_anchor(tmp_path)
    _, _, sm = make_world_and_model(anchor)
    mem, bridge = make_memory()
    emo = NatlifeEmotion()
    cfg = PersonalStateConfig(state_dim=32, self_model_dim=8, max_context_tokens=48)
    asm = PersonalStateAssembler(anchor=anchor, emotion=emo, bridge=bridge, config=cfg)
    appraisal = torch.tensor([[0.8, 0.7, 0.6, 0.0, 0.0, 0.0]])
    packet = bridge.build_packet(["预算表"], goal="核对")
    built = asm.build(self_model=sm, appraisal=appraisal, packet=packet)
    assert built["state_vec"].shape == (1, 32) and torch.isfinite(built["state_vec"]).all()
    assert built["anchor_digest"] == anchor.digest and built["anchor_version"] == anchor.version

    ctx = asm.build_context("下一步做什么？", tok, packet=packet, self_model=sm, max_tokens=48)
    assert 0 < ctx["token_count"] <= 48
    assert "下一步" in ctx["text"]
    assert "128,460" not in ctx["text"]  # detail not expanded into low context
    assert ctx["input_ids"].shape == (1, ctx["token_count"])
    # Evidence is optional; user request is retained and context can be very small.
    ctx_no_ev = asm.build_context("下一步做什么？", tok, packet=packet, self_model=sm,
                                  max_tokens=48, include_evidence=False)
    assert ctx_no_ev["evidence_included"] is False and "下一步" in ctx_no_ev["text"]
    tiny = asm.build_context("下一步做什么？", tok, packet=packet, self_model=sm, max_tokens=4)
    assert tiny["token_count"] == 4 and tiny["truncated"] is True
    assert ctx["token_count"] <= 48 and ctx_no_ev["token_count"] <= 48

    # State changes with emotion/self-model/memory; anchor digest remains stable.
    emo2 = emo(torch.tensor([[0.0, 0.0, 0.0, 0.9, 0.0, 0.8]]))
    packet2 = bridge.build_packet(["预算表"], include_details=True)
    s_emo = compose_personal_state(emo2, packet, bridge, sm, anchor=anchor, state_dim=32)
    s_mem = compose_personal_state(emo(appraisal), packet2, bridge, sm,
                                   anchor=anchor, state_dim=32)
    assert not torch.equal(built["state_vec"], s_emo)
    assert not torch.equal(built["state_vec"], s_mem)
    assert asm.build(self_model=sm, appraisal=appraisal, packet=packet)["anchor_digest"] == anchor.digest


def test_personal_state_conditions_natlife_model_and_context_works(tmp_path):
    tok = load_bytebpe_tokenizer()
    anchor = make_anchor(tmp_path)
    _, _, sm = make_world_and_model(anchor)
    mem, bridge = make_memory()
    emo = NatlifeEmotion()
    asm = PersonalStateAssembler(anchor=anchor, emotion=emo, bridge=bridge)
    packet = bridge.build_packet(["预算表"])
    appraisal = torch.tensor([[0.8, 0.7, 0.6, 0.0, 0.0, 0.0]])
    state = asm.build(self_model=sm, appraisal=appraisal, packet=packet)["state_vec"]
    ctx = asm.build_context("下一步做什么？", tok, packet=packet, self_model=sm, max_tokens=48)

    torch.manual_seed(0)
    model = NatlifeModel(NatlifeConfig(
        vocab_size=tok.vocab_size, d_model=32, n_heads=4, n_kv_heads=2, n_layers=2,
        max_seq_len=128, local_window_size=64, global_attn_every=2,
        top_k=2, initial_experts=4, expert_hidden=48, shared_hidden=32,
        state_dim=32, router_mode="flat",
    )).eval()
    ids = ctx["input_ids"]
    with torch.no_grad():
        base = model(ids)["logits"]
        with_state = model(ids, state_vec=state)["logits"]
    # Zero-init StateAdapter: birth-safe.
    assert torch.allclose(base, with_state, atol=1e-7, rtol=1e-6)
    with torch.no_grad():
        model.state_adapter.net[-1].weight.normal_(0.0, 0.05)
        model.state_adapter.net[-1].bias.normal_(0.0, 0.05)
        out_a = model(ids, state_vec=state)["logits"]
        other_emo = emo(torch.tensor([[0.0, 0.0, 0.0, 0.9, 0.0, 0.8]]))
        state_b = compose_personal_state(other_emo, packet, bridge, sm, anchor=anchor, state_dim=32)
        out_b = model(ids, state_vec=state_b)["logits"]
        # Changing self-model also changes conditioning.
        ws2, _, sm2 = make_world_and_model(anchor)
        ws2.tasks["t1"].confirmed["step2"] = "核对到第 37 行"
        sm2 = build_self_model(ws2, anchor, ws2.tasks["t1"])
        state_c = compose_personal_state(emo(appraisal), packet, bridge, sm2, anchor=anchor, state_dim=32)
        out_c = model(ids, state_vec=state_c)["logits"]
    assert not torch.allclose(out_a, out_b, atol=1e-6)
    assert not torch.allclose(out_a, out_c, atol=1e-6)
    assert not torch.allclose(out_a, base, atol=1e-6)
