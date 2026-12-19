"""N1b tests: emotion core, state adapter, patch-memory bridge and model integration."""

from __future__ import annotations

import torch

from fusion.patch_memory import PatchMemory, PatchStore
from natlife.adapters import PatchMemoryBridge, StateAdapter, compose_state_vector
from natlife.emotion import (
    APPRAISAL_NAMES, BEHAVIOR_NAMES, CHANNEL_NAMES, EmotionConfig, EmotionCore,
    EmotionExpressionHeads, NatlifeEmotion,
)
from natlife.model import NatlifeConfig, NatlifeModel


def tiny_model():
    torch.manual_seed(0)
    return NatlifeModel(NatlifeConfig(
        vocab_size=512, d_model=32, n_heads=4, n_kv_heads=2, n_layers=2,
        max_seq_len=32, local_window_size=16, global_attn_every=2,
        top_k=2, initial_experts=4, expert_hidden=48, shared_hidden=32,
        state_dim=24,
    ))


def make_bridge(max_items=3, max_chars=200, feature_dim=8):
    mem = PatchMemory(PatchStore(":memory:"))
    mem.remember_episode(
        scope="personal",
        gist="昨天核对了预算表，确认到第 36 行，并标记了异常",
        details=[
            {"content": "金额为 128,460 元", "cues": ["预算表", "金额"]},
            {"content": "回执 rc_36，第 36 行已确认", "cues": ["预算表", "回执"]},
        ],
        cues=["预算表", "核对"], source_refs=["budget_table", "user_message:1"],
        theme="预算表",
    )
    return mem, PatchMemoryBridge(mem, max_items=max_items, max_chars=max_chars,
                                  feature_dim=feature_dim)


def test_emotion_core_structure_and_dynamics():
    torch.manual_seed(1)
    emo = NatlifeEmotion()
    appraisal = torch.tensor([[0.8, 0.7, 0.6, 0.0, 0.0, 0.0],
                              [0.0, 0.0, 0.0, 0.9, 0.0, 0.8]])
    out = emo(appraisal)
    assert out["channels"].shape == (2, len(CHANNEL_NAMES)) == (2, 4)
    assert out["state_vec"].shape == (2, emo.state_dim) == (2, 16)
    assert out["expressions"].shape == (2, 4, 4)
    assert out["behavior_bias"].shape == (2, len(BEHAVIOR_NAMES))
    assert out["tone"].shape == (2, 2)
    assert (out["channels"] >= 0).all() and (out["channels"] <= 1).all()
    assert (out["behavior_bias"].abs() <= 1).all()
    assert torch.isfinite(out["state_vec"]).all()
    # Dynamics: prev state is blended toward the new target (which includes the
    # learned core recurrence from prev core).
    prev = emo.core.initial_state(2)
    prev["channels"] = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    core_target = emo.core.appraisal_proj(appraisal) + 0.25 * torch.tanh(
        emo.core.core_recurrent(prev["core"]))
    target = torch.sigmoid(emo.core.channel_head(core_target))
    nxt = emo.core(appraisal, prev=prev, decay=0.5)
    assert torch.allclose(nxt["channels"], 0.5 * prev["channels"] + 0.5 * target, atol=1e-6)
    # Gradients flow to the shared core and expression heads.
    loss = out["channels"].sum() + out["behavior_bias"].pow(2).sum() + out["expressions"].pow(2).sum()
    loss.backward()
    assert emo.core.channel_head.weight.grad is not None
    assert emo.expression.behavior_head.weight.grad is not None


def test_emotion_core_learns_appraisal_channel_mapping():
    torch.manual_seed(2)
    core = EmotionCore(EmotionConfig(core_dim=10, hidden_dim=32))
    opt = torch.optim.AdamW(core.parameters(), lr=0.03)
    # goal_progress, certainty, social_warmth, threat, loss, unfairness
    appraisals = torch.tensor([
        [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],   # joy
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],   # fear
        [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],   # sadness
        [0.0, 0.0, 0.0, 0.4, 0.0, 1.0],   # anger
    ])
    targets = torch.tensor([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
    ])
    for _ in range(250):
        pred = core(appraisals)["channels"]
        loss = torch.nn.functional.mse_loss(pred, targets)
        opt.zero_grad(); loss.backward(); opt.step()
    pred = core(appraisals)["channels"].detach()
    assert pred.argmax(dim=-1).tolist() == [0, 3, 2, 1]  # joy, fear, sadness, anger


def test_expression_heads_and_behavior_bias_respond_to_channels():
    torch.manual_seed(3)
    heads = EmotionExpressionHeads(EmotionConfig())
    core = torch.zeros(1, 10)
    base = {"core": core, "channels": torch.zeros(1, 4),
            "valence": torch.zeros(1), "arousal": torch.zeros(1)}
    joy = {**base, "channels": torch.tensor([[1.0, 0.0, 0.0, 0.0]])}
    fear = {**base, "channels": torch.tensor([[0.0, 0.0, 0.0, 1.0]])}
    o0, o1, o2 = heads(base), heads(joy), heads(fear)
    assert not torch.allclose(o0["behavior_bias"], o1["behavior_bias"])
    assert not torch.allclose(o1["behavior_bias"], o2["behavior_bias"])
    assert not torch.allclose(o0["expressions"], o1["expressions"])
    assert (o1["expressions"].abs() <= 1).all()
    assert (o1["tone"].abs() <= 1).all()
    loss = o1["behavior_bias"].sum() + o1["expressions"].sum()
    loss.backward()
    assert heads.behavior_head.weight.grad is not None
    assert any(h.weight.grad is not None for h in heads.channel_heads)


def test_state_adapter_is_birth_safe_and_conditioning_changes_output():
    torch.manual_seed(4)
    m = tiny_model().eval()
    ids = torch.randint(0, 512, (2, 8))
    state = torch.randn(2, 24)
    with torch.no_grad():
        base = m(ids)["logits"]
        with_state = m(ids, state_vec=state)["logits"]
    # Zero-initialized adapter: at birth state conditioning is an exact no-op.
    assert torch.allclose(base, with_state, atol=1e-7, rtol=1e-6)
    assert torch.count_nonzero(m.state_adapter.net[-1].weight) == 0
    assert torch.count_nonzero(m.state_adapter.net[-1].bias) == 0
    # After adaptation, state changes output; different states differ.
    with torch.no_grad():
        m.state_adapter.net[-1].weight.normal_(0.0, 0.05)
        m.state_adapter.net[-1].bias.normal_(0.0, 0.05)
        out_a = m(ids, state_vec=state)["logits"]
        out_b = m(ids, state_vec=torch.zeros(2, 24))["logits"]
    assert not torch.allclose(out_a, out_b, atol=1e-6)
    assert not torch.allclose(out_a, base, atol=1e-6)
    # Gradients flow through the adapter and state vector.
    m.train()
    sv = torch.randn(2, 24, requires_grad=True)
    loss = m(ids, state_vec=sv)["logits"].pow(2).mean()
    loss.backward()
    assert sv.grad is not None and torch.isfinite(sv.grad).all()
    assert m.state_adapter.net[0].weight.grad is not None


def test_patch_memory_bridge_gist_first_details_conflicts_deletion_and_bounds():
    mem, bridge = make_bridge(max_items=2, max_chars=120)
    packet = bridge.build_packet(["预算表"], goal="核对")
    assert packet["gist"] and "第 36 行" in packet["evidence_text"]
    assert "128,460" not in packet["evidence_text"]  # gist-first, details on demand
    assert packet["detail_refs"]
    assert packet["source_refs"] == ["budget_table", "user_message:1"]
    assert len(packet["evidence_text"]) <= 120
    v1 = bridge.feature_vector(packet)
    v2 = bridge.feature_vector(packet)
    assert v1.shape == (8,) and torch.isfinite(v1).all()
    assert torch.equal(v1, v2)

    detailed = bridge.build_packet(["预算表"], include_details=True)
    assert "128,460" in detailed["evidence_text"]
    assert detailed["details"]
    assert len(detailed["evidence_text"]) <= 120
    assert detailed["truncated"] or len(detailed["items"]) <= 6

    # Conflict is preserved, never silently merged.
    mem.add_claim(scope="personal", subject="预算表", predicate="金额", value="128,460 元",
                  source_refs=["budget_table"], cues=["预算表", "金额"])
    mem.add_claim(scope="personal", subject="预算表", predicate="金额", value="131,200 元",
                  source_refs=["budget_table/v3"], cues=["预算表", "金额"])
    conflict_packet = bridge.build_packet(["预算表", "金额"])
    assert conflict_packet["conflicts"]
    assert not torch.equal(bridge.feature_vector(conflict_packet), v1)

    # Deletion propagates: no evidence, gap reported, feature vector changes.
    mem.delete_source("budget_table", scope="personal")
    mem.delete_source("user_message:1", scope="personal")
    mem.delete_source("budget_table/v3", scope="personal")
    deleted_packet = bridge.build_packet(["预算表"])
    assert deleted_packet["evidence_text"] == ""
    assert deleted_packet["gaps"] == ["no_matching_memory"]
    assert deleted_packet["patch_ids"] == []
    assert not torch.equal(bridge.feature_vector(deleted_packet), v1)


def test_compose_emotion_memory_state_and_model_conditioning():
    torch.manual_seed(5)
    mem, bridge = make_bridge()
    emo = NatlifeEmotion()
    emotion_state = emo(torch.tensor([[0.9, 0.8, 0.7, 0.0, 0.0, 0.0]]))
    packet = bridge.build_packet(["预算表"])
    state = compose_state_vector(emotion_state, packet, bridge, state_dim=24)
    assert state.shape == (1, 24) and torch.isfinite(state).all()

    model = tiny_model().eval()
    ids = torch.randint(0, 512, (1, 8))
    with torch.no_grad():
        base = model(ids)["logits"]
        with_state = model(ids, state_vec=state)["logits"]
    assert torch.allclose(base, with_state, atol=1e-7, rtol=1e-6)  # birth-safe
    with torch.no_grad():
        model.state_adapter.net[-1].weight.normal_(0.0, 0.05)
        model.state_adapter.net[-1].bias.normal_(0.0, 0.05)
        with_mem = model(ids, state_vec=state)["logits"]
        mem.delete_source("budget_table", scope="personal")
        mem.delete_source("user_message:1", scope="personal")
        deleted_packet = bridge.build_packet(["预算表"])
        state2 = compose_state_vector(emotion_state, deleted_packet, bridge, state_dim=24)
        with_deleted = model(ids, state_vec=state2)["logits"]
    assert not torch.allclose(with_mem, base, atol=1e-6)
    assert not torch.allclose(with_mem, with_deleted, atol=1e-7)
    assert not torch.allclose(state, state2)
