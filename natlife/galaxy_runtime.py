"""Local Galaxy v0.1 chat, asynchronous tasks and private skill practice."""

from __future__ import annotations

import argparse
import asyncio
from collections import defaultdict
import re
from pathlib import Path
from uuid import uuid4

from .autonomy import GalaxyWork, NeuralPolicy, Scheduler
from .batch_decode import chat_many, client_for
from .context_eval import MemoryKeeper, SYSTEM, build_messages
from .experience import Experience

ADAPTERS = Path(__file__).parent / "adapters"

# Only selects a specialist. No answers or reference labels are supplied.
SOCIAL = re.compile(
    "扮演|角色|你是一|演一|你像|口吻|你是谁|你是.*吗|你有.*(感|情)|你.*(陪|名字|觉得我)|"
    "我们认识|回到你|谢谢你|感谢你|开心|难过|难受|沮丧|孤独|委屈|害怕|紧张|慌|焦虑|激动|"
    "吵架|失眠|睡不|高兴|升职|晋升|获奖|拿奖|录取|通过了|考上|恭喜|安慰|心情|和你分享|被批评|心里|朋友"
)
FACTUAL = re.compile(
    "翻译|只回答|只输出|总结|已知|多少钱|核对|核验|不一致|冲突|等于|分给|编号|几行|算一下"
)


def route(messages):
    q = messages[-1]["content"]
    user_text = [m["content"] for m in messages if m["role"] == "user"]
    if any("【长期记忆摘要】" in m["content"] for m in messages if m["role"] == "system"):
        return "context"
    if not FACTUAL.search(q) and (SOCIAL.search(q) or any(SOCIAL.search(t) for t in user_text[-3:-1])):
        return "social"
    if len(user_text) > 1 or "项目" in q:
        return "context"
    return "skills"


class Galaxy:
    def __init__(self, *, context, skills, social, threads=3):
        self.adapters = dict(context=context, skills=skills, social=social)
        self.threads = threads
        self.clients = {}

    def get(self, name):
        path = self.adapters[name]
        if path not in self.clients:
            self.clients[path] = client_for(path, self.threads)
        return self.clients[path]

    @staticmethod
    def prepare(messages):
        lane = route(messages)
        # Only remove our own default wrapper for the task-trained expert.
        cleaned = [
            m for m in messages if not (lane == "skills" and m == dict(role="system", content=SYSTEM))
        ]
        if lane != "skills" and not any(m["role"] == "system" for m in cleaned):
            cleaned = [dict(role="system", content=SYSTEM)] + cleaned
        return lane, cleaned

    def many(self, items, limit):
        groups = defaultdict(list)
        result = [None] * len(items)
        for i, item in enumerate(items):
            lane, messages = self.prepare(item)
            groups[lane].append((i, messages))
        for lane, group in groups.items():
            outputs = chat_many(self.get(lane), [g[1] for g in group], limit)
            for (i, _), answer in zip(group, outputs, strict=True):
                result[i] = answer
        return result

    def chat(self, messages, *, max_tokens=48, temperature=0.0):
        lane, prepared = self.prepare(messages)
        response = self.get(lane).chat(prepared, max_tokens=max_tokens, temperature=temperature)
        response.raw["specialist"] = lane
        return response


class PersonalChat:
    """One local writer per directory. A private skill never affects other scopes."""

    def __init__(self, galaxy, folder, *, idle_seconds=60):
        self.galaxy = galaxy
        self.learner = Experience(
            folder,
            galaxy.adapters["skills"],
            controls=[
                dict(query="把“你好”翻译成英文。", target="Hello."),
                dict(query="日本的首都是哪座城市？", target="东京。"),
                dict(query="仅回答数字：一加一等于几？", target="2"),
            ],
            threads=galaxy.threads,
        )
        self.memory = MemoryKeeper()
        self.history = []
        self.sources = {}
        self.last = None
        self.private = None
        self.private_path = None
        self.idle_seconds = idle_seconds

    async def __aenter__(self):
        planner = await asyncio.to_thread(
            client_for, self.galaxy.adapters["context"], self.galaxy.threads
        )
        work = GalaxyWork(self.galaxy, planner)
        policy = await asyncio.to_thread(NeuralPolicy, planner)
        self.scheduler = Scheduler(
            policy,
            work.think,
            work.act,
            work.wander,
            consolidate=self.learner.on_idle,
            idle_seconds=self.idle_seconds,
        )
        await self.scheduler.__aenter__()
        return self

    async def __aexit__(self, *exc):
        await self.scheduler.__aexit__(*exc)

    def remember(self, name, text):
        if not text.strip():
            raise ValueError("empty memory")
        if name in self.sources:
            self.memory.mem.delete_source(self.sources[name], scope="personal")
        self.sources[name] = self.memory.ingest(
            text,
            cues=[name, *re.findall(r"\w{2,8}", text)],
            concept=dict(gist=text, cues=[name], theme=name),
        )

    def _ask(self, q, practice):
        if practice:
            path = self.learner.route(uuid4().hex)
            if path != self.private_path:
                self.private = client_for(path, self.galaxy.threads)
                self.private_path = path
            response = self.private.chat([dict(role="user", content=q)], max_tokens=32)
            self.last = (q, response.text, path)
        else:
            self.last = None
            use_memory = any(name in q for name in self.sources) or (
                bool(self.sources) and re.search("预算|评审|负责人|之前|刚才|项目", q)
            )
            if use_memory:
                messages = build_messages("patch_memory", self.history, q, self.memory)
            else:
                tail = self.history[-4:] if self.history and not FACTUAL.search(q) else []
                messages = [*tail, dict(role="user", content=q)]
            response = self.galaxy.chat(messages)
            self.history = (
                self.history
                + [dict(role="user", content=q), dict(role="assistant", content=response.text)]
            )[-6:]
        return response.text

    async def ask(self, q, practice=False):
        async with self.scheduler.foreground():
            return await asyncio.to_thread(self._ask, q, practice)

    def correct(self, target=None):
        if self.last is None:
            raise ValueError("请先用 /practice 提交一个可核对的任务。")
        q, output, path = self.last
        self.last = None
        return self.learner.observe(
            q, output, output if target is None else target, verified=True, version=path
        )


async def chat(args):
    galaxy = Galaxy(context=args.context, skills=args.skills, social=args.social, threads=args.threads)
    async with PersonalChat(galaxy, args.profile, idle_seconds=args.idle) as app:
        print("Galaxy v0.1  /task /stop /ideas /remember /practice /fix /ok /quit")
        app.scheduler.on_output = print
        running = None

        async def task(prompt):
            state = await app.scheduler.run(prompt)
            print("任务结束，保留最近", len(state.outputs), "段输出。")

        while True:
            try:
                q = (await asyncio.to_thread(input, "> ")).strip()
                if q == "/quit":
                    break
                if q == "/stop":
                    app.scheduler.stop()
                elif q == "/ideas":
                    print(*app.scheduler.ideas, sep="\n")
                elif running and not running.done():
                    print("任务进行中，输入 /stop 可中止。")
                elif q.startswith("/task "):
                    running = asyncio.create_task(task(q[6:]))
                elif q.startswith("/remember "):
                    app.remember(*q.split(maxsplit=2)[1:])
                elif q.startswith("/practice "):
                    print(await app.ask(q[10:], True))
                elif q == "/ok" or q.startswith("/fix "):
                    app.correct(None if q == "/ok" else q[5:])
                elif q:
                    print(await app.ask(q))
            except (EOFError, KeyboardInterrupt):
                break
            except ValueError as exc:
                print(exc)
        app.scheduler.stop()
        if running:
            await running


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key, default in (("context", "galaxy24"), ("skills", "skills24"), ("social", "social24")):
        parser.add_argument("--" + key, type=Path, default=ADAPTERS / (default + ".pt"))
    parser.add_argument("--profile", type=Path, default=ADAPTERS / "personal")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--idle", type=float, default=60.0)
    asyncio.run(chat(parser.parse_args()))
