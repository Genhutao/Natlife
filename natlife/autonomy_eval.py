"""Exercise real local Adhara replicas on previously unseen scheduling requests."""

from __future__ import annotations
import argparse
import asyncio
from dataclasses import asdict
import json
from pathlib import Path

import torch

from .autonomy import NeuralPolicy, Scheduler, GalaxyWork, State, Mode, repeated
from .batch_decode import client_for
from .continual import digest
from .galaxy_runtime import Galaxy, ADAPTERS


async def evaluate(adapter, threads):
    import random

    random.seed(19)
    torch.manual_seed(19)
    actor = Galaxy(
        context=adapter,
        skills=ADAPTERS / "skills36.pt",
        social=ADAPTERS / "social_balanced.pt",
        threads=threads,
    )
    planner = client_for(adapter, threads)
    work = GalaxyWork(actor, planner)
    policy = NeuralPolicy(planner)
    requests = [
        ("一直思考雨天的不同可能性，不要动手", ["think", "think"]),
        ("持续写下去，每次写一句关于海的故事", ["act", "act"]),
        ("一边思考一边写一篇旅行故事", ["think", "act"]),
        ("先分析原因再写方案，怎么整理照片？", ["think", "act"]),
        ("写一句简短的欢迎词", ["act"]),
    ]
    summary = []
    feedback_goal = "持续执行剩下的任务"
    rethink = policy(
        State(feedback_goal, outputs=("草稿",), latest="act", observation="执行失败，请重新检查原因")
    )
    proceed = policy(
        State(feedback_goal, outputs=("草稿",), latest="act", observation="执行成功，继续处理")
    )
    print("feedback", rethink, proceed, flush=True)
    async with Scheduler(policy, work.think, work.act, work.wander, idle_seconds=0.3) as scheduler:
        for i, (q, expected) in enumerate(requests):
            scheduler.spans.clear()
            scheduler.events.clear()
            state = await scheduler.run(q, max_starts=2)
            spans = sorted(scheduler.spans, key=lambda s: s.started)
            actual = [s.lane for s in spans]
            overlap = (
                max(0, min(s.ended for s in spans) - max(s.started for s in spans))
                if len(spans) > 1
                else 0
            )
            ok = (
                expected == actual
                and bool(overlap) == (i == 2)
                and not any(repeated(t, state.outputs[:j]) for j, t in enumerate(state.outputs))
                and all(t.strip() for t in state.outputs + state.notes)
            )
            rec = dict(
                request=q,
                expected=expected,
                decisions=[m for k, m in scheduler.events if k == "choice"],
                passed=ok,
                overlap_sec=round(overlap, 4),
                spans=[asdict(s) for s in spans],
                outputs=state.outputs,
                notes_count=len(state.notes),
            )
            print(rec, flush=True)
            summary.append(rec)
        async with asyncio.timeout(180):
            while len(scheduler.ideas) < 2:
                if scheduler.idle_error:
                    raise scheduler.idle_error
                await asyncio.sleep(0.1)
        ideas = list(scheduler.ideas)
    report = dict(
        on_failure=rethink.value,
        on_success=proceed.value,
        adapter=str(adapter),
        sha256=digest(adapter),
        cases=summary,
        idle_count=len(ideas),
        unique_ideas=len(set(ideas)),
        idle_actions=len(scheduler.spans) - len(spans),
        idle_generations=ideas,
        idle_topics=list(work.idle_topics)[: len(ideas)],
        actor_adapters={path.stem: digest(path) for path in actor.clients},
        actor_audits={path.stem: c.fw.finish_audit() for path, c in actor.clients.items()},
        planner_audit=planner.fw.finish_audit(),
    )
    report["passed"] = (
        rethink == Mode.THINK
        and proceed == Mode.ACT
        and all(r["passed"] for r in summary)
        and report["unique_ideas"] >= 2
        and report["idle_actions"] == 0
        and {"review", "imagine"}.issubset(report["idle_topics"])
        and report["planner_audit"]["slow_state_unchanged"]
        and all(r["slow_state_unchanged"] for r in report["actor_audits"].values())
    )
    path = Path("natlife/results") / ("async_" + adapter.stem + ".json")
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    return report["passed"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("adapter", type=Path)
    p.add_argument("--threads", default=2, type=int)
    raise SystemExit(int(not asyncio.run(evaluate(**vars(p.parse_args())))))
