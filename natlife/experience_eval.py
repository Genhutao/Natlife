"""End-to-end experience test. A fictional studio supplies verified routing outcomes."""

import argparse
import asyncio
import json
from pathlib import Path
from uuid import uuid4

from .autonomy import Scheduler
from .batch_decode import chat_many, client_for
from .experience import Experience, measure

# The private conventions are intentionally absent from the base prompts.
DEPARTMENTS = {"插画": "松组", "配音": "竹组"}
CONTROLS = [
    dict(query="把“你好”翻译成英文。", target="Hello."),
    dict(query="日本的首都是哪座城市？", target="东京。"),
    dict(query="仅回答数字：一加一等于几？", target="2"),
]


def job(name, kind):
    return dict(query=f"绘声社《{name}》的{kind}订单，分给哪个组？只说组名。", target=DEPARTMENTS[kind])


def run_trial(learner, blind):
    trial = learner.state["canary"]
    if not trial:
        return []
    # Real requests bucketed into the trial by the same routing code as chat.
    cases = []
    client = client_for(trial["path"], threads=2)
    for item in blind[:4]:
        if not learner.state["canary"]:
            break
        request_id = next(
            str(i)
            for i in range(10000)
            if learner.route(str(i)) == trial["path"] and str(i) not in {r["request_id"] for r in cases}
        )
        prompt = [[dict(role="user", content=item["query"])]]
        response = chat_many(client, prompt, limit=16)[0]
        cases.append(dict(request_id=request_id, response=response, percent=trial["percent"], **item))
        learner.observe(item["query"], response, item["target"], verified=True, version=trial["path"])
    return cases


async def evaluate(base, threads):
    root = Path("natlife/adapters") / ("lab_" + uuid4().hex)
    scope = Experience(root, base, controls=CONTROLS, threads=threads)
    names = "小舟 春雨 黑板 蝴蝶 银河 荷叶 金秋 故里 月牙 铅笔 沙丘 绿洲 远方 峰顶 贝壳 云朵 海浪 火车 清晨 森林 鲸鱼 稻田 音乐盒 雪花 晴天 鹿群 橘子 小狗 钟声 灯笼 松果 草帽".split()
    rows = [job(name, list(DEPARTMENTS)[i % 2]) for i, name in enumerate(names)]
    blind = [
        job(name, list(DEPARTMENTS)[i % 2])
        for i, name in enumerate(
            "纸飞机 黄昏 峡谷 礼物 小船 书店 玻璃窗 古城 竹林 脚印 雨伞 水塘".split()
        )
    ]
    initial = await asyncio.to_thread(measure, base, rows + blind, threads)
    for c in initial[: len(rows)]:
        scope.observe(c["query"], c["response"], c["target"], verified=True, version=str(base.resolve()))
    print("observed errors", len(scope.state["pending"]), flush=True)
    ready = asyncio.Event()

    async def idle(_):
        ready.set()
        return ""

    async with Scheduler(
        None, None, None, idle, consolidate=scope.on_idle, idle_seconds=0.1
    ) as scheduler:
        while not ready.is_set():
            if scheduler.idle_error:
                raise scheduler.idle_error
            await asyncio.sleep(0.25)
    if not scope.state["history"]:
        raise RuntimeError(list(scheduler.events))
    event = scope.state["history"][0]
    print("candidate", event["event"], flush=True)
    rollout = await asyncio.to_thread(run_trial, scope, blind)
    restarted = Experience(root, base, controls=CONTROLS, threads=threads)
    after = await asyncio.to_thread(measure, restarted.state["active"], blind[4:], threads)
    before = initial[-len(after) :]
    report = dict(
        training_observations=initial[: len(rows)],
        trial=event,
        canary=rollout,
        history=[h["event"] for h in scope.state["history"]],
        reloaded=restarted.state["active"],
        unseen_before=before,
        unseen_after=after,
        before=sum(r["passed"] for r in before),
        after=sum(r["passed"] for r in after),
    )
    report["passed"] = (
        report["history"] == ["canary", "promote"]
        and report["after"] >= 6
        and report["after"] > report["before"]
    )
    path = Path("natlife/results") / ("experience_" + base.stem + ".json")
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print(report["history"], report["before"], report["after"])
    return report["passed"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("--threads", type=int, default=3)
    raise SystemExit(int(not asyncio.run(evaluate(**vars(p.parse_args())))))
