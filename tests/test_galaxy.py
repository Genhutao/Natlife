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
    from natlife.field_eval import CHECKS, PAIRS

    reserved = {c["prompt"] for c in CASES} | {c["query"] for c in PROBES}
    reserved.update(c[1] for c in NEW)
    reserved.update(c[1] for c in CHECKS + PAIRS)
    reserved.update(c[2] for c in DIALOGUE)
    for file in (
        "galaxy_mix.jsonl",
        "skills.jsonl",
        "social_practice.jsonl",
        "skills_practice.jsonl",
        "skills_refine.jsonl",
        "social_refine.jsonl",
        "social_balance.jsonl",
        "reasoning.jsonl",
    ):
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


def test_output_and_observation_are_separate():
    from natlife.autonomy import repeated

    assert repeated("海，那座城市总在等待。", ["海，那座城市，总在等待。"])
    assert not repeated("他走到海边。", ["书架上的相册。"])
    assert Outcome("执行失败").observation == ""
    assert Outcome("草稿", observation="执行失败").observation == "执行失败"


def test_specialist_selection_preserves_user_messages():
    from natlife.galaxy_runtime import Galaxy

    for q, lane in [
        ("我今天好紧张", "social"),
        ("这是哪个项目？", "context"),
        ("总共多少钱？", "skills"),
    ]:
        item = dict(role="user", content=q)
        selected, prompt = Galaxy.prepare([item])
        assert selected == lane and prompt[-1] == item
    history = [dict(role="user", content="你扮演小猫"), dict(role="assistant", content="喵")]
    assert Galaxy.prepare(history + [dict(role="user", content="吃点东西吧")])[0] == "social"


def test_batched_runner_matches_native_when_available():
    import os
    import pytest

    if not os.environ.get("FUSION_TEST_FROZEN"):
        pytest.skip("enable checkpoint parity")
    from natlife.batch_decode import client_for, greedy
    from natlife.distill import messages_to_prompt_ids

    fw = client_for(None, threads=3).fw
    ids = [
        messages_to_prompt_ids(fw.tokenizer, [dict(role="user", content=q)])
        for q in ["你好", "我在写报告，需要一句简洁的话。", "旅行计划。" * 180 + "请总结。"]
    ]
    for prompt, answer in zip(ids, greedy(fw, ids, 6), strict=True):
        assert answer == fw.generate(prompt, max_new_tokens=6).new_token_ids


def test_live_chat_memory_update_and_role_exit(tmp_path):
    from types import SimpleNamespace
    from natlife.galaxy_runtime import Galaxy, PersonalChat

    base = tmp_path / "skills.pt"
    base.write_bytes(b"mock")

    def prompt_view(msgs, **kwargs):
        return SimpleNamespace(text=msgs[0]["content"])

    galaxy = SimpleNamespace(adapters={"skills": base}, threads=2, chat=prompt_view)

    async def exercise():
        app = PersonalChat(galaxy, tmp_path)
        app.scheduler = Scheduler(None, None, None, None)
        app.remember("桃花", "桃花项目，预算200万元")
        assert "200万元" in await app.ask("桃花项目预算呢？")
        app.remember("桃花", "桃花项目，预算300万元")
        updated = await app.ask("桃花项目最新预算呢？")
        assert "300万元" in updated and "200万元" not in updated
        app.memory.mem.store.close()

    asyncio.run(exercise())
    lane, prepared = Galaxy.prepare(
        [
            dict(role="user", content="扮演一只猫"),
            dict(role="assistant", content="喵"),
            dict(role="user", content="别演了，做回你自己"),
        ]
    )
    assert lane == "social" and all("喵" not in m["content"] for m in prepared)


def test_reject_missing_control_or_partial_regression():
    assert not improved([dict(passed=False)] * 6, [dict(passed=True)] * 6, 5)
    assert not improved(
        [dict(passed=False)] * 5 + [dict(passed=True)],
        [dict(passed=True)] * 3 + [dict(passed=False)] * 2 + [dict(passed=True)],
        5,
    )


def test_local_worker_feedback_and_idle_sources():
    from natlife.autonomy import GalaxyWork, State

    async def run():
        work = GalaxyWork(object(), object())
        prompts = []

        async def generate(client, query, temperature=0.0):
            prompts.append(query)
            return "潮水涌上沙滩。"

        work.reply = generate
        state = State("请写一段海边的故事")
        ok = await work.act(state)
        assert ok.observation == "已完成一项"
        fail = await work.act(State(state.goal, outputs=(ok.text,)))
        assert "执行失败" in fail.observation and len(prompts) == 3
        await work.wander(())
        assert state.goal in prompts[-1]
        await work.wander(("联想",))
        assert "自由联想" in prompts[-1] and list(work.idle_topics) == ["review", "imagine"]

    asyncio.run(run())
