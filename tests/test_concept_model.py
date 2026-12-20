import json
import random
from pathlib import Path

import pytest
import torch

from natlife.concept_eval import load
from natlife.concept_model import ConceptNatlife
from natlife.concept_session import Session
from natlife.concept_train import batch, names, objective, scenario
from natlife.continual import digest
from natlife.model import NatlifeConfig

ROOT = Path(__file__).resolve().parents[1] / "natlife"


def small():
    torch.manual_seed(27)
    return ConceptNatlife(
        NatlifeConfig(d_model=32, n_layers=1, n_heads=4, n_kv_heads=2, initial_experts=3),
        lexical=True,
        log_age=True,
        adaptive=True,
    )


def test_sparse_trunk_and_concept_writes_are_trained():
    model = small()
    rng = random.Random(13)
    samples = [scenario(rng, kind=k) for k in ("direct", "affect", "implicit_chain", "update")]
    x, l, q, ql = batch(samples)
    memory = model.remember(x, l)
    out = model(q, ql, memory=memory)
    loss, acc = objective(out, samples)
    loss.backward()
    for param in (
        model.pool.weight,
        model.write.weight,
        model.read.weight,
        model.decay,
        model.carry.weight,
        model.support[0].weight,
        model.behavior.router_w,
        model.blocks[0].sparse.router_w,
        model.blocks[0].attn.qkv_proj.weight,
    ):
        assert param.grad is not None and param.grad.isfinite().all() and param.grad.abs().sum() > 0
    assert memory.key.shape == (4, 8, 32)
    assert set(vars(memory)) == {"key", "value", "evidence", "salience"}
    assert not set(names(False)) & set(names(True))


@torch.inference_mode()
def test_chunk_and_online_writes_are_equivalent_and_bounded():
    model = small().eval()
    x, l, q, ql = batch([scenario(random.Random(19))])
    all_at_once = model.remember(x, l)
    state = None
    for i in range(x.size(1)):
        state = model.remember(x[:, i : i + 1], l[:, i : i + 1], state)
    a = model(q, ql, memory=state)
    b = model(q, ql, memory=all_at_once)
    torch.testing.assert_close(a["logits"], b["logits"], atol=3e-5, rtol=1e-4)
    shifted = model.remember(x[:, :1], l[:, :1], state, limit=3)
    assert shifted.key.shape[1] == 3
    torch.testing.assert_close(shifted.key[:, :2], state.key[:, -2:])
    assert state.key.shape[1] == 8
    with pytest.raises(ValueError):
        model.remember(x, l, limit=2)


def test_checkpoint_evidence_and_ablations():
    def read(name):
        return json.loads((ROOT / "results" / (name + ".json")).read_text(encoding="utf8"))

    train = read("train_n1_depth")
    ev = read("eval_n1_depth")
    gpu = read("gpu_n1_depth")
    stress = read("n1_depth_stress")
    assert train["parent_sha256"] == read("train_n1_dialogue")["sha256"]
    assert train["sha256"] == ev["sha256"] == gpu["sha256"] == stress["sha256"]
    assert len(gpu["cases"]) == len(ev["manual"]) + len(stress["manual"])
    assert gpu["passed"] and all(all(x["same"]) and x["error"] < 0.01 for x in gpu["cases"])
    for item in ("standard", "long", "rephrased"):
        suite = ev[item]
        assert suite["correct"] == sum(r["full"] for r in suite["results"].values())
        assert suite["correct"] >= 0.95 * suite["n"]
    for item, ablation in (
        ("implicit", "focus"),
        ("chain", "hop"),
        ("direct", "concept"),
        ("update", "decay"),
        ("affect", "affect"),
    ):
        result = ev["standard"]["results"][item]
        assert result["evidence"] >= result[ablation] + 32
    assert stress["correct"] == sum(row["token"] == row["target"] for row in stress["manual"])


def test_frozen_model_focus_and_explicit_recall():
    path = ROOT / "adapters" / "n1_depth.pt"
    if not path.exists():
        pytest.skip("train the local N1 checkpoint first")
    report = json.loads((ROOT / "results" / "train_n1_depth.json").read_text(encoding="utf8"))
    assert digest(path) == report["sha256"]
    state = Session(load(path))
    for text in ["照片放在箱子。", "箱子在书房。", "接下来聊照片。"]:
        state.record(text)
    assert state.predict("它在哪个房间？")["token"] == "书房"
    for _ in range(16):
        state.record("电脑放在沙发。")
    assert state.predict("它在哪个房间？")["token"] == "问"
    assert state.predict("照片在哪个房间？")["token"] == "书房"
    state.clear()
    assert state.state is None and not state.turn
