import json

import pytest
import torch

from natlife.concept_eval import load
from natlife.concept_session import Session
from natlife.concept_train import ROOT, batch
from natlife.continual import digest
from natlife.idle_eval import scenarios
from natlife.utterance import Utterance, load_decoder, speak


def read(name):
    return json.loads((ROOT / "results" / (name + ".json")).read_text(encoding="utf8"))


def test_idle_intervention_does_not_change_the_query():
    for _, a, b in scenarios():
        assert a.query is None and b.query is None
        assert a.target != b.target and a.turns[a.second] != b.turns[b.second]
        assert a.first == b.first and a.focus == b.focus
        assert len(a.turns) == len(b.turns)
        assert [i for i, (t, u) in enumerate(zip(a.turns, b.turns)) if t != u] == [a.second]
    samples = next(scenarios())[1:]
    _, _, q, ql = batch(samples)
    assert torch.equal(q[0], q[1]) and ql.tolist() == [1, 1]


def test_fused_and_unrolled_gru_agree():
    with torch.random.fork_rng():
        torch.manual_seed(94)
        decoder = Utterance()
        x = torch.randn(4, 7, 192)
        h = torch.randn(1, 4, 128)
        torch.testing.assert_close(decoder.gru(x, h), decoder.unrolled(x, h))


def test_mixture_provenance_and_ablations():
    mix = read("train_n1_mixture")
    assert mix["experts"]["context"] == read("train_n1_depth")["sha256"]
    assert mix["experts"]["revision"] == read("train_n1_bind")["sha256"]
    idle = read("idle_n1_mixture")
    voice = read("voice_n1")
    gpu = read("gpu_n1_mixture")
    assert mix["sha256"] == idle["sha256"] == gpu["sha256"] == voice["parent_sha256"]
    assert voice["sha256"] == read("train_n1_voice")["sha256"] == gpu["voice_sha256"]
    assert gpu["passed"] and len(gpu["cases"]) == 44
    assert all(r["same_sentence"] and all(r["same"]) and r["error"] < 0.01 for r in gpu["cases"])
    assert sum(r["both"] for r in idle["pairs"].values()) >= 210
    for k, stats in idle["pairs"].items():
        assert stats["n"] == 128
        assert stats["full"] >= stats["sourced"] > stats["focus"]
        assert stats["full"] > stats["hop"]
    assert read("n1_mixture_stress")["correct"] >= read("n1_depth_stress")["correct"]
    for group in voice["groups"].values():
        assert group["signals"] == sum(r["signal"] for r in group["cases"])
        assert group["decisions"] == sum(r["target"] == r["decision"]["token"] for r in group["cases"])


@torch.no_grad()
def test_generated_sentences_depend_on_retained_facts_and_feedback():
    base = ROOT / "adapters" / "n1_mixture.pt"
    voice = ROOT / "adapters" / "n1_voice.pt"
    if not base.exists() or not voice.exists():
        pytest.skip("train both N1 weights to replay live generation")
    assert digest(base) == read("train_n1_mixture")["sha256"]
    s = Session(load(base))
    head = load_decoder(voice, base)
    for place in ("书房", "卧室"):
        s.clear()
        for fact in ("照片放在箱子。", f"箱子在{place}。", "接下来聊照片。"):
            s.record(fact)
        sentence = speak(head, s, "它在哪个房间？")
        assert sentence["ended"] and place in sentence["text"]
        assert s.predict("它在哪个房间？")["first"] == 1
    for sample in next(scenarios())[1:]:
        s.clear()
        for line in sample.turns:
            s.record(line)
        out = s.predict(None)
        assert out["token"] == sample.target
        assert out["first"] == sample.first + 1 and out["second"] == sample.second + 1
        assert s.turn == len(sample.turns)
        assert s.predict(None) == out
