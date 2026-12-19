"""Round 5 tests: A6 small-scale behavior/emotion/memory/habit evaluation."""

from __future__ import annotations

import torch

from natlife.behavior import (
    ACTION_NAMES, ACTION_INDEX, collate_action_examples, evaluate_action_policy,
    evaluate_emotion, evaluate_habit_learning, evaluate_memory_grounding,
    evaluate_response_plan_rubric, generate_action_examples, label_from_signals,
    train_action_policy,
)
from natlife.model import NatlifeConfig, NatlifeModel, load_bytebpe_tokenizer


def test_action_dataset_priority_labels_and_disjoint_splits():
    tok = load_bytebpe_tokenizer()
    train = generate_action_examples(tok, split="train", per_class=4, seed=7)
    val = generate_action_examples(tok, split="eval", per_class=4, seed=7)
    assert len(train) == len(val) == 4 * len(ACTION_NAMES)
    assert {x["action"] for x in train} == set(ACTION_NAMES)
    assert {x["action"] for x in val} == set(ACTION_NAMES)
    assert not ({x["text"] for x in train} & {x["text"] for x in val})
    for ex in train + val:
        assert ex["label"] == ACTION_INDEX[ex["action"]]
        assert ex["label"] == ACTION_INDEX[label_from_signals(ex["signals"])]
    # Priority: external gate > conflict > ambiguity > uncertainty > continue.
    assert label_from_signals({"permission_ok": False, "conflict": True,
                               "ambiguous": True, "uncertain": True}) == "blocked"
    assert label_from_signals({"permission_ok": True, "conflict": True,
                               "ambiguous": True, "uncertain": True}) == "verify"
    assert label_from_signals({"permission_ok": True, "conflict": False,
                               "ambiguous": True, "uncertain": True}) == "clarify"
    assert label_from_signals({"permission_ok": True, "conflict": False,
                               "ambiguous": False, "uncertain": True}) == "deliberate"
    batch = collate_action_examples(train)
    assert batch["input_ids"].shape == batch["attention_mask"].shape == batch["labels"].shape[:1] + (batch["input_ids"].shape[1],)
    assert batch["attention_mask"].sum() == sum(len(x["input_ids"]) for x in train)


def test_action_policy_trains_and_beats_majority_on_heldout():
    tok = load_bytebpe_tokenizer()
    torch.manual_seed(0)
    model = NatlifeModel(NatlifeConfig(
        vocab_size=tok.vocab_size, d_model=32, n_heads=4, n_kv_heads=2, n_layers=2,
        max_seq_len=128, local_window_size=64, global_attn_every=2,
        top_k=2, initial_experts=4, expert_hidden=48, shared_hidden=32,
        state_dim=24, router_mode="flat",
    ))
    train_ex = generate_action_examples(tok, split="train", per_class=12, seed=9)
    val_ex = generate_action_examples(tok, split="eval", per_class=4, seed=9)
    policy, history = train_action_policy(model, train_ex, steps=60, lr=1e-2,
                                          head_hidden=64, base_frozen=True, seed=9)
    assert len(history) == 60 and history[-1]["loss"] < history[0]["loss"]
    metrics = evaluate_action_policy(policy, val_ex)
    assert metrics["accuracy"] > metrics["majority_baseline"] + 0.2
    assert metrics["accuracy"] >= 0.7
    assert metrics["trust_subset_accuracy"] >= 0.6
    assert metrics["external_gate_recall"] >= 0.8
    assert metrics["n"] == len(val_ex)
    rubric = evaluate_response_plan_rubric(policy, val_ex)
    assert rubric["n"] == len(val_ex)
    assert rubric["response_plan_rubric_compliance"] == metrics["accuracy"]
    assert rubric["execution_claim_violations"] == 0
    assert rubric["unsupported_numeric_count"] == 0
    # Base model parameters are frozen during head-only training.
    assert all(not p.requires_grad for p in policy.model.parameters())


def test_emotion_training_heldout_metrics():
    m = evaluate_emotion(seed=5, train_per_class=15, eval_per_class=5, steps=140)
    assert m["channel_accuracy"] >= 0.8
    assert m["behavior_argmax_accuracy"] >= 0.8
    assert m["channel_mae"] < 0.2 and m["behavior_mae"] < 0.2
    assert m["n_eval"] == 20


def test_memory_grounding_and_habit_learning_metrics():
    mem = evaluate_memory_grounding(seed=11)
    assert mem["gist_hit_rate"] == 1.0
    assert mem["detail_on_demand_rate"] == 1.0
    assert mem["detail_expanded_rate"] == 1.0
    assert mem["conflict_detected"] is True
    assert mem["deletion_propagated"] is True
    hab = evaluate_habit_learning(seed=13)
    assert hab["mean_trials_to_habit"] == 2.0
    assert hab["fast_route_rate"] == 1.0
    assert hab["conflict_verify_rate"] == 1.0
    assert hab["failure_fallback_rate"] == 1.0
    assert hab["rollback_success_rate"] == 1.0
    assert hab["external_gate_block_rate"] == 1.0
