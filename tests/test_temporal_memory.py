import json
import os
from datetime import date, timedelta

import pytest
import torch

from natlife.concept_train import ROOT
from natlife.continual import digest
from natlife.fast_episode import Retention
from natlife.timeline import (
    DAYS,
    FIELDS,
    OUTSIDE,
    Observation,
    TimelineN1,
    batch_text,
    decode,
    symbols,
)
from natlife.trace_memory import Timeline, TimelineMemory, load_timeline

START = date(2028, 2, 28)


def report(name):
    return json.loads((ROOT / "results" / (name + ".json")).read_text(encoding="utf8"))


def test_codepoints_and_fallback():
    for text in ["中文测试", "日记2028-02-29！", "⁂ガラス🌠，.！？", "a\x00ÿ", "é‧和朋友一起吃饭。"]:
        assert decode(list(symbols(text))) == text
    with pytest.raises(ValueError):
        decode([0])
    with pytest.raises(ValueError):
        batch_text([""])


@pytest.fixture
def memory():
    with torch.random.fork_rng():
        torch.manual_seed(343)
        return TimelineMemory(TimelineN1(), Retention()).eval()


def event(memory, field=1, age=0, text="鱼汤", peer="小明", vivid=False, write=True):
    slot = torch.full((FIELDS,), -30.0)
    slot[field] = 30
    ages = torch.full((DAYS + 2,), -30.0)
    ages[age] = 30

    def block(s, n):
        values = memory.encoder.tok_emb(torch.tensor(list(symbols(s))))
        values = torch.nn.functional.normalize(values, dim=-1)
        return torch.nn.functional.pad(values, (0, 0, 0, n - len(values)))

    return Observation(
        slot,
        ages,
        torch.tensor([30.0 if v else -30.0 for v in [write, vivid, bool(peer), not write]]),
        torch.empty(0),
        block(text, 8),
        block(peer, 4),
    )


@torch.no_grad()
def test_delta_updates_are_local_corrective_and_date_specific(memory):
    memory.retention.calibration.weight.zero_()
    memory.retention.calibration.bias.fill_(20)
    t = Timeline(memory)
    t.write(event(memory), START)
    snapshot = t.state
    old = snapshot.weights.clone()
    t.write(event(memory, field=2, text="面条"), START)
    t.write(event(memory, text="蛋糕"), START)
    t.write(event(memory, text="汤面", write=False), START)
    assert torch.equal(snapshot.weights, old)

    def ask(age, field=1):
        return t.predict(event(memory, age=age, field=field, write=False), START + timedelta(days=2))

    assert ask(2)["token"] == "蛋糕" and ask(2)["source"] == 3
    assert ask(2, 2)["token"] == "面条" and ask(2, 2)["source"] == 2
    t.write(event(memory, age=1, text="蒸蛋"), START + timedelta(days=2))
    assert ask(2)["token"] == "蛋糕"
    assert ask(1)["token"] == "蒸蛋" and ask(1)["source"] == 5
    assert ask(0)["token"] is None
    assert ask(OUTSIDE)["token"] is None
    assert old.shape == t.state.weights.shape
    assert not memory.advance(t.state, START + timedelta(days=DAYS + 2)).any()
    with pytest.raises(ValueError):
        t.write(event(memory), START)


def test_fast_weights_receive_and_forget_experience(memory):
    state = memory.empty(START)
    o = event(memory)
    o.flags.requires_grad_(True)
    new = memory.write(state, START, o)
    w = memory.advance(new, START + timedelta(days=3))
    w.square().sum().backward()
    assert torch.isfinite(o.flags.grad).all() and o.flags.grad.abs().sum() > 0
    assert memory.retention.rate.grad.abs().sum() > 0
    assert not state.weights.any()
    assert 0 < w.norm() < new.weights.norm()


@torch.no_grad()
def test_temporal_checkpoint_live_memory_and_isolation():
    names = ["n1_contrast", "n1_cue"]
    if not all((ROOT / "adapters" / (n + ".pt")).exists() for n in names):
        pytest.skip("local model not trained")
    model = load_timeline("n1_contrast")
    baseline = {k: v.clone() for k, v in model.named_parameters()}
    a, b = Timeline(model), Timeline(model)
    a.record("我在午饭跟朋友一起吃了豆腐。", START)
    b.record("中午我和小满一起吃了煎饺。", START)
    q = "昨天中午吃了什么？"
    tomorrow = START + timedelta(days=1)
    assert a.recall(q, tomorrow)["token"] == "豆腐"
    assert b.recall(q, tomorrow)["token"] == "煎饺"
    later = START + timedelta(days=24)
    assert a.recall("24天前中午我吃了什么？", later)["token"] is None
    assert a.recall("24天前中午我跟朋友一起吃了什么？", later)["token"] == "豆腐"
    assert a.recall("24天前中午我跟小满一起吃了什么？", later)["token"] is None
    assert all(torch.equal(v, baseline[k]) for k, v in model.named_parameters())
    assert set(vars(a.state)) == {"weights", "day", "count"}
    assert a.state.count == b.state.count == 1

    if os.getenv("FUSION_TEST_FROZEN") == "1":
        assert report("train_n1_contrast")["sha256"] == digest(ROOT / "adapters" / "n1_contrast.pt")
        assert report("train_n1_cue")["sha256"] == digest(ROOT / "adapters" / "n1_cue.pt")


def test_temporal_reports_use_the_same_checkpoints():
    for name in ("episode_n1_contrast", "n1_contrast_days", "n1_contrast_audit", "gpu_n1_contrast"):
        data = report(name)
        assert data["encoder"] == report("train_n1_contrast")["sha256"]
        assert data["retention"] == report("train_n1_cue")["sha256"]


def test_max_likelihood_span_preserves_original_contiguity():
    from natlife.timeline import segment_indices

    logits = torch.tensor([[1.1, -12.0, -4.0, 2.0, 2.0], [-1.0] * 5, [5.0, -1.0, 3.0, -3.0, 1.0]])
    assert segment_indices(logits, 3).tolist() == [[3, 4, 5], [5, 5, 5], [0, 1, 2]]
    assert segment_indices(logits, 1).tolist() == [[3], [5], [0]]


def test_evidence_and_cue_ablations():
    groups = report("episode_n1_contrast")["groups"]
    for name in (
        "yesterday",
        "ordinary24",
        "cued24",
        "cued24_wrong_person",
        "vivid24",
        "stream1024",
        "plan_after_correction",
    ):
        g = groups[name]
        assert g["n"] == g["exact"] == 96 and not g["wrong_source"]
    assert groups["ordinary24"]["abstained"] == 96
    for name in ("cued24_without_cue", "vivid24_without_salience"):
        assert groups[name]["abstained"] == 96 and not groups[name]["exact"]
    stress = report("n1_contrast_days")
    for key in ("stream4096", "paraphrased"):
        assert sum(x["exact"] for x in stress[key]["fields"]) == stress[key]["n"] == 256
    gpu = report("gpu_n1_contrast")
    assert gpu["passed"] and gpu["correct"] == len(gpu["cases"]) == 14
