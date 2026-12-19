import asyncio
import json

import torch
from torch import nn

from natlife.adhara_lora import fold_for_inference, save_lora
from natlife.autonomy import Scheduler, Mode, Outcome
from natlife.continual import grow_from, answer_loss
from natlife.curriculum import read
from natlife.experience import Experience, improved
from natlife.real_model_eval import CASES
from natlife.persona_eval import PROBES
from natlife.transfer_eval import NEW, DIALOGUE, score
from natlife.gpu_check import rotation


def test_splits():
    reserved = {c["prompt"] for c in CASES} | {c["query"] for c in PROBES}
    reserved.update(c[1] for c in NEW)
    reserved.update(c[2] for c in DIALOGUE)
    for file in ("galaxy_mix.jsonl", "skills.jsonl", "social_practice.jsonl"):
        rows = read(file)
        seen = set()
        for row in rows:
            assert row["messages"][-1]["content"] not in reserved
            key = json.dumps(row["messages"], sort_keys=True, ensure_ascii=False)
            assert key not in seen
            assert not any(s in key + row["target"] for s in ("星桥", "云桥", "<think>", "作为AI"))
            seen.add(key)
    rows = read("galaxy_mix.jsonl")
    assert len(rows) >= 650
    assert len({r["meta"]["project"] for r in rows if r["meta"].get("project")}) >= 40
    assert sum(len(r["messages"]) >= 4 for r in rows) >= 300


def test_growth_preserves_prediction_and_freeze(tmp_path):
    def small():
        model = nn.Module()
        model.blocks = nn.ModuleList([nn.Module()])
        model.blocks[0].affect_mod = nn.Linear(3, 6)
        return model

    old = small()
    new = small()
    new.load_state_dict(old.state_dict())
    grow_from(old, None, 2, 7)
    x = torch.randn(4, 3)
    with torch.no_grad():
        old.blocks[0].affect_mod.B.normal_()
    save_lora(old, tmp_path / "old.pt", r=2, alpha=7)
    trainable = grow_from(new, tmp_path / "old.pt", 4, 5)
    assert sum(p.numel() for p in trainable) == 36
    pred = new.blocks[0].affect_mod(x)
    assert torch.allclose(pred, old.blocks[0].affect_mod(x), atol=1e-6)
    pred.sum().backward()
    assert new.blocks[0].affect_mod.base.weight.grad is None
    assert new.blocks[0].affect_mod.B.grad[:, 2:].abs().sum() > 0
    assert fold_for_inference(new) == 1
    assert torch.allclose(pred, new.blocks[0].affect_mod(x), atol=1e-6)


def test_shifted_answers_and_padding():
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.tok = nn.Embedding(12, 5)
            self.lm_head = nn.Linear(5, 12)

        def forward(self, ids, **kw):
            return dict(logits=self.lm_head(self.tok(ids)))

    model = Tiny()
    pairs = [([1, 2], [4, 7, 3]), ([4], [1])]
    loss = answer_loss(model, pairs, 0)
    ref = torch.stack(
        [
            nn.functional.cross_entropy(
                model(torch.tensor(p + t[:-1]))["logits"][len(p) - 1 :], torch.tensor(t)
            )
            for p, t in pairs
        ]
    ).mean()
    assert torch.allclose(loss, ref)
    assert not model.lm_head._forward_pre_hooks


def test_rotation():
    x = torch.randn(3, 6, 2, 8).transpose(1, 2)
    cos, sin = torch.randn(6, 8), torch.randn(6, 8)
    ref = x * cos + x.unflatten(-1, (4, 2)).flip(-1).flatten(-2) * torch.tensor([-1.0, 1.0] * 4) * sin
    assert torch.allclose(rotation(8, "cpu")(x, cos, sin), ref)


def test_concurrent_events_and_cancellation():
    async def run():
        ready = asyncio.Event()
        progress = asyncio.Event()

        async def thinker(s):
            ready.set()
            await progress.wait()
            return Outcome("plan")

        async def actor(s):
            await ready.wait()
            if s.outputs:
                progress.set()
                await asyncio.sleep(0.01)
            return Outcome("draft")

        engine = Scheduler(lambda s: Mode.BOTH, thinker, actor, None)
        s = await asyncio.wait_for(engine.run("work", max_starts=3), 1)
        assert s.outputs == ("draft", "draft") and s.notes == ("plan",)
        assert engine.spans[0].lane == "act"
        assert engine.spans[1].started <= engine.spans[0].ended
        task = asyncio.create_task(engine.run("ongoing"))
        await asyncio.sleep(0.02)
        engine.stop()
        await asyncio.wait_for(task, 1)
        assert not engine._foreground.locked()

    asyncio.run(run())


def test_idle_interruption_and_shutdown():
    async def run():
        idle = asyncio.Event()
        resume = asyncio.Event()

        async def wander(history):
            idle.set()
            await resume.wait()
            return "idea"

        async def reply(state):
            return Outcome("done", complete=True)

        async with Scheduler(lambda s: Mode.ACT, reply, reply, wander, idle_seconds=0.01) as engine:
            await asyncio.wait_for(idle.wait(), 1)
            s = await engine.run("hello")
            resume.set()
            assert s.outputs == ("done",) and not engine.ideas
            await asyncio.sleep(0.04)
            assert engine.ideas and len(engine.ideas) <= 16
        assert engine._idle.done()
        async with Scheduler(None, None, None, None) as empty:
            pass
        assert empty._idle.done()

    asyncio.run(asyncio.wait_for(run(), 2))


def test_feedback_isolation_canary_rollback(tmp_path, monkeypatch):
    import natlife.experience as xp

    base = tmp_path / "base.pt"
    torch.save({"r": 24}, base)
    controls = [dict(query="control", target="ok")]
    learner = Experience(tmp_path, base, controls=controls)
    assert not learner.observe("secret", "x", "y", verified=False)
    for i in range(16):
        learner.observe(f"item{i}", "no", "yes", verified=True)
    learner.observe("item1", "no", "yes", verified=True)
    assert len(learner.state["pending"]) == 16
    trained = []

    def train(path, out, **kwargs):
        assert kwargs["rank"] == 28
        trained.extend(json.loads(l)["messages"][0]["content"] for l in path.read_text().splitlines())
        out.write_bytes(b"trial")
        return {}

    def measure(adapter, rows, threads):
        return [dict(passed=adapter != str(base) or r["query"] == "control", **r) for r in rows]

    monkeypatch.setattr(xp, "fit", train)
    monkeypatch.setattr(xp, "measure", measure)
    event = learner.review()
    assert event["event"] == "canary"
    assert not set(trained) & {c["query"] for c in event["after"]}
    trial = learner.state["canary"]["path"]
    assert {learner.route(str(i)) for i in range(200)} == {trial, str(base)}
    learner.observe("live", "fail", "ok", verified=True, version=trial)
    assert learner.state["canary"] is None
    assert Experience(tmp_path, base, controls=controls).state["active"] == str(base)
    assert learner.state["history"][-1]["event"] == "rollback"


def test_no_automatic_acceptance_on_regression():
    before = [dict(passed=p) for p in [0, 0, 0, 0, 1]]
    after = [dict(passed=p) for p in [1, 1, 1, 1, 0]]
    assert not improved(before, after, 4)
    assert not improved(before, before, 4)
    assert not score("春节，是农历新年。", *NEW[6][2:])
