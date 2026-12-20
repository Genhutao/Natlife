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
from .roles import EXIT_ROLE, PREFIX, current

ADAPTERS = Path(__file__).parent / "adapters"

# Only selects a specialist. No answers or reference labels are supplied.
SOCIAL = re.compile(
    "扮演|角色|你是.{1,16}的|你是一|陪我|演一|你像|口吻|你是谁|你是.*吗|你有.*(感|情)|你.*(陪|名字|觉得我)|"
    "我们认识|回到你|谢谢你|感谢你|开心|难过|难受|沮丧|孤独|委屈|害怕|紧张|慌|焦虑|激动|"
    "吵架|失眠|睡不|高兴|升职|晋升|获奖|拿奖|录取|通过了|考上|恭喜|安慰|心情|和你分享|被批评|心里|朋友"
)
FACTUAL = re.compile(
    "翻译|只回答|只输出|总结|已知|多少钱|核对|核验|不一致|冲突|等于|分给|编号|几行|算一下"
)


def route(messages):
    role, _ = current(messages)
    if role:
        return role.specialist(messages[-1]["content"])
    return _ordinary_route(messages)


def _ordinary_route(messages):
    q = messages[-1]["content"]
    if EXIT_ROLE.search(q):
        return "social"
    user_text = [m["content"] for m in messages if m["role"] == "user"]
    if any("【长期记忆摘要】" in m["content"] for m in messages if m["role"] == "system"):
        return "context"
    if not FACTUAL.search(q) and (SOCIAL.search(q) or any(SOCIAL.search(t) for t in user_text[-3:-1])):
        return "social"
    if len(user_text) > 1 or "项目" in q:
        return "context"
    return "skills"


class Galaxy:
    def __init__(self, *, context, skills, social, threads=3, roles=None):
        self.adapters = dict(context=context, skills=skills, social=social)
        self.adapters["roles"] = roles or ADAPTERS / "roles36.pt"
        self.threads = threads
        self.clients = {}

    def get(self, name):
        path = self.adapters[name]
        if path not in self.clients:
            self.clients[path] = client_for(path, self.threads)
        return self.clients[path]

    @staticmethod
    def prepare(messages):
        active, started = current(messages)
        messages = [
            m for m in messages if not (m["role"] == "system" and m["content"].startswith(PREFIX))
        ]
        lane = _ordinary_route(messages)
        if active:
            systems = [m for m in messages if m["role"] == "system" and m["content"] != SYSTEM]
            dialog = [m for m in messages if m["role"] != "system"]
            if started:
                dialog = dialog[-1:]
            if active.specialist(dialog[-1]["content"]) == "roles":
                if any(m["role"] == "assistant" and "Galaxy" in m["content"] for m in dialog[-3:]):
                    dialog = dialog[-1:]
                return "roles", [*systems, dict(role="system", content=active.system()), *dialog[-3:]]
            lane = "social"
            if not any(m["role"] == "user" and m["content"] == active.cue for m in dialog):
                systems.append(dict(role="system", content=SYSTEM + "\n" + active.cue))
            messages = systems + dialog
        if EXIT_ROLE.search(messages[-1]["content"]):
            # Exclude in-character demonstrations when returning to default.
            messages = [m for m in messages[:-1] if m["role"] == "system"] + messages[-1:]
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
        self.role = None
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
        try:
            await self.scheduler.__aexit__(*exc)
        finally:
            self.memory.mem.store.close()

    def remember(self, name, text):
        if not name.strip() or not text.strip():
            raise ValueError("empty memory")
        if name in self.sources:
            self.memory.mem.delete_source(self.sources[name], scope="personal")
        self.sources[name] = self.memory.ingest(
            text,
            cues=[name, *re.findall(r"\w{2,8}", text)],
            concept=dict(gist=text, cues=[name], theme=name),
        )

    def _messages(self, q):
        # SQLite connections belong to the session thread. Resolve the memory
        # packet here, then hand only the prompt to the generation worker.
        if EXIT_ROLE.search(q):
            self.history.clear()
        if self.role:
            return [self.role.packet(), *self.history[-2:], dict(role="user", content=q)]
        use_memory = any(name in q for name in self.sources) or (
            bool(self.sources) and re.search("预算|评审|负责人|之前|刚才|项目", q)
        )
        if use_memory:
            return build_messages("patch_memory", self.history, q, self.memory)
        tail = self.history[-4:] if self.history and not FACTUAL.search(q) else []
        return [*tail, dict(role="user", content=q)]

    def _skill_reply(self, q, path):
        if path == str(Path(self.galaxy.adapters["skills"]).resolve()):
            client = self.galaxy.get("skills")
        else:
            if self.private_path != path:
                self.private = client_for(path, self.galaxy.threads)
                self.private_path = path
            client = self.private
        return client.chat([dict(role="user", content=q)], max_tokens=32)

    async def ask(self, q, practice=False):
        async with self.scheduler.foreground():
            self.last = None
            messages = None if practice else self._messages(q)
            if practice or route(messages) == "skills":
                path = self.learner.route(uuid4().hex)
                response = await asyncio.to_thread(self._skill_reply, q, path)
                self.last = (q, response.text, path)
            else:
                response = await asyncio.to_thread(self.galaxy.chat, messages)
            if not practice:
                self.role, changed = current(messages)
                if changed:
                    self.history.clear()
                self.history = (
                    self.history
                    + [dict(role="user", content=q), dict(role="assistant", content=response.text)]
                )[-6:]
            return response.text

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
                if running and running.done():
                    running.result()
                    running = None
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
                    parts = q.split(maxsplit=2)
                    if len(parts) != 3:
                        raise ValueError("用法 /remember 名称 内容")
                    app.remember(*parts[1:])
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
    for key, default in (("context", "galaxy24"), ("skills", "skills36"), ("social", "social_balanced")):
        parser.add_argument("--" + key, type=Path, default=ADAPTERS / (default + ".pt"))
    parser.add_argument("--profile", type=Path, default=ADAPTERS / "personal")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--idle", type=float, default=60.0)
    asyncio.run(chat(parser.parse_args()))
