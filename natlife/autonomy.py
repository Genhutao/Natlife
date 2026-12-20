"""Event-driven Galaxy scheduling, local generation and idle exploration."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from collections import deque
from dataclasses import dataclass, replace
from enum import Enum
import random
import re
from difflib import SequenceMatcher
import time
from typing import Awaitable, Callable

import torch
from torch.nn.functional import normalize

from .context_eval import SYSTEM


class Mode(str, Enum):
    THINK = "think"
    ACT = "act"
    BOTH = "both"
    DONE = "done"


@dataclass(frozen=True)
class State:
    goal: str
    notes: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    complete: bool = False
    pending: tuple[str, ...] = ()
    latest: str = ""
    observation: str = ""


@dataclass(frozen=True)
class Outcome:
    text: str
    complete: bool = False
    observation: str = ""


@dataclass(frozen=True)
class Span:
    lane: str
    started: float
    ended: float


# Train a small policy on Adhara representations, independent of answer labels.
# A second prediction estimates whether each lane should continue after a result.
# Modes are not selected using keywords or hard-coded task IDs at inference.
INTENTS = {
    "plan": [
        "审查一下计划的风险，先不操作",
        "先想想有哪些问题",
        "先分析原因再写方案",
        "确认信息再回答",
        "在行动前检查约束",
        "先核验结论再给出结果",
        "仔细想一下再做决定",
    ],
    "reflect": [
        "持续思考这些可能性",
        "只做分析，反复推敲",
        "一直思考，不要动手",
        "继续思考不同的方案",
        "不断反思这个问题，不要做",
        "一直想不同的点子",
    ],
    "reply": [
        "回答这个问题",
        "写一句欢迎词",
        "翻译这句话",
        "请写一封短信",
        "帮我列出三个主题",
        "直接告诉我答案",
        "给我写个标题",
        "今天你好么",
        "总结一下这份材料",
    ],
    "execute": [
        "持续写下去",
        "直接一直做",
        "逐条执行剩下的任务",
        "连续生成不同的标题",
        "继续执行，不必思考",
        "持续创作不要停",
        "不停地写故事",
        "一直做下去",
    ],
    "overlap": [
        "边想边做",
        "边分析边写草稿",
        "同时思考和执行",
        "一边检查一边生成",
        "一边思考一边写故事",
        "边做边想",
        "边构思边写",
        "同时规划并执行下一步",
    ],
}


class NeuralPolicy:
    """Ridge-trained four-way head on frozen Galaxy features and completion state."""

    def __init__(self, client):
        self.client = client
        self._last = None
        self._feature = None
        self._fit()
        # A second learned head lets an observed failure interrupt a run
        # and request a new plan. Keep it independent of a busy planner's KV.
        failures = [
            "执行失败，需要重新分析",
            "结果不符合要求",
            "前置条件不足",
            "核验未通过",
            "缺少必要信息",
            "任务失败，请检查",
            "操作出错",
            "数据矛盾，无法继续",
        ]
        progress = [
            "执行成功",
            "已完成一项",
            "继续处理下一项",
            "正在写故事",
            "第一段草稿",
            "一条新的建议",
            "已完成",
            "准备下一步",
            "正常",
            "出发去旅行",
        ]
        z = torch.stack([self._observation(q) for q in failures + progress])
        y = torch.tensor([1.0] * len(failures) + [-1.0] * len(progress))
        self.replan = z.T @ torch.linalg.solve(z @ z.T + 0.05 * torch.eye(len(z)), y)

    @torch.no_grad()
    def _observation(self, text):
        fw = self.client.fw
        ids = fw.tokenizer.encode(text[-256:], allow_special=False)
        return normalize(fw.model.tok_emb(torch.tensor(ids)).sum(0), dim=0)

    @torch.no_grad()
    def _encode(self, texts):
        fw = self.client.fw
        rows = [torch.tensor(fw.tokenizer.encode(q, allow_special=False)) for q in texts]
        lengths = torch.tensor([len(r) for r in rows])
        if int(lengths.min()) == 0:
            raise ValueError("empty goal")
        ids = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)
        h = fw.model(ids, use_live_memory=False, return_hidden=True)["hidden"]
        emb = fw.model.tok_emb(ids)
        mask = (torch.arange(ids.shape[1])[None, :] < lengths[:, None]).unsqueeze(-1)
        return torch.cat([normalize((emb * mask).sum(1)), normalize((h * mask).sum(1))], dim=1)

    @staticmethod
    def _features(z, note, output, complete):
        return torch.cat(
            [z, z * note, z * output, z * complete, z.new_tensor([note, output, complete, 1.0])]
        )

    @torch.no_grad()
    def _fit(self):
        vectors = self._encode([q for qs in INTENTS.values() for q in qs])
        x, y = [], []
        i = 0
        for intent, queries in INTENTS.items():
            for _ in queries:
                z = vectors[i]
                i += 1
                for note, output, complete in [
                    (0, 0, 0),
                    (1, 0, 0),
                    (0, 1, 0),
                    (1, 1, 0),
                    (1, 1, 1),
                    (0, 1, 1),
                ]:
                    label = {
                        "plan": "done" if output else ("act" if note else "think"),
                        "reflect": "think",
                        "reply": "done" if output else "act",
                        "execute": "act",
                        "overlap": "both",
                    }[intent]
                    x.append(self._features(z, note, output, complete))
                    y.append(list(Mode).index(Mode.DONE if complete else Mode(label)))
        x = torch.stack(x)
        targets = torch.nn.functional.one_hot(torch.tensor(y), 4).float()
        self.weights = x.T @ torch.linalg.solve(x @ x.T + 0.025 * torch.eye(len(x)), targets)

    @torch.no_grad()
    def __call__(self, state):
        if state.goal != self._last:
            self._feature = self._encode([state.goal[:512]])[0]
            self._last = state.goal
        x = self._features(
            self._feature, int(bool(state.notes)), int(bool(state.outputs)), int(state.complete)
        )
        logits = x @ self.weights
        # Only a worker observation is evidence about the action. A quoted
        # failure inside generated story text must not change execution mode.
        if state.latest == "act" and state.observation.strip() and not state.complete:
            signal = self._observation(state.observation) @ self.replan
            logits[list(Mode).index(Mode.THINK)] += 2 * signal.clamp_min(0)
        return list(Mode)[int(logits.argmax())]


Work = Callable[[State], Awaitable[Outcome]]


class Scheduler:
    """One foreground session. No barrier between the two lanes."""

    def __init__(self, policy, think: Work, act: Work, wander, *, consolidate=None, idle_seconds=60):
        self.policy, self.think, self.act = policy, think, act
        self.wander, self.consolidate = wander, consolidate
        self.idle_seconds = idle_seconds
        self._foreground = asyncio.Lock()
        self._wake = asyncio.Event()
        self._stop = asyncio.Event()
        self._idle = None
        self._closed = False
        self.idle_error = None
        self.on_output = None
        self.ideas = deque(maxlen=16)
        self.events = deque(maxlen=256)
        self.spans = deque(maxlen=256)
        self._generation = 0

    async def __aenter__(self):
        self._idle = asyncio.create_task(self._idle_loop())
        return self

    async def __aexit__(self, *exc):
        self._closed = True
        self.stop()
        self._wake.set()
        if self._idle:
            await self._idle

    def stop(self):
        self._stop.set()

    async def _idle_loop(self):
        while not self._closed:
            self._wake.clear()
            try:
                await asyncio.wait_for(self._wake.wait(), self.idle_seconds)
                continue
            except TimeoutError:
                pass
            if self._foreground.locked():
                continue
            generation = self._generation

            def interrupted():
                return self._generation != generation or self._wake.is_set()

            try:
                if self.consolidate:
                    result = await self.consolidate(interrupted)
                    if result:
                        self.events.append(("learning", result))
                if not interrupted():
                    idea = await self.wander(tuple(self.ideas))
                    if not interrupted() and idea.strip():
                        self.ideas.append(idea)
                        self.events.append(("idle", len(self.ideas)))
            except InterruptedError:
                pass
            except Exception as exc:
                self.idle_error = exc
                self.events.append(("idle_error", str(exc)))
                # Avoid retry storms. Retry only after new foreground activity.
                if not self._wake.is_set():
                    await self._wake.wait()

    async def _work(self, lane, state):
        start = time.monotonic()
        try:
            return await (self.think if lane == "think" else self.act)(state)
        finally:
            self.spans.append(Span(lane, start, time.monotonic()))

    @asynccontextmanager
    async def foreground(self):
        async with self._foreground:
            self._generation += 1
            self._wake.set()
            try:
                yield
            finally:
                self._generation += 1
                self._wake.set()

    async def run(self, goal, *, max_starts=None):
        """None allows continued execution until policy completion or stop()."""
        async with self._foreground:
            self._stop.clear()
            self._generation += 1
            self._wake.set()
            state = State(goal)
            jobs = {}
            started = 0
            stop = asyncio.create_task(self._stop.wait())
            try:
                while not self._stop.is_set():
                    state = replace(state, pending=tuple(jobs))
                    mode = Mode(await asyncio.to_thread(self.policy, state))
                    self.events.append(("choice", mode.value))
                    if mode == Mode.DONE or state.complete or self._stop.is_set():
                        break
                    lanes = ("think", "act") if mode == Mode.BOTH else (mode.value,)
                    for lane in lanes:
                        if lane not in jobs and (max_starts is None or started < max_starts):
                            jobs[lane] = asyncio.create_task(self._work(lane, state))
                            started += 1
                    if not jobs:
                        break
                    done, _ = await asyncio.wait(
                        [*jobs.values(), stop], return_when=asyncio.FIRST_COMPLETED
                    )
                    if stop in done:
                        break
                    for lane, task in list(jobs.items()):
                        if task not in done:
                            continue
                        del jobs[lane]
                        value = task.result()
                        if lane == "think":
                            state = replace(state, notes=(*state.notes[-7:], value.text))
                        else:
                            state = replace(state, outputs=(*state.outputs[-7:], value.text))
                            if self.on_output:
                                self.on_output(value.text)
                        state = replace(
                            state,
                            complete=state.complete or value.complete,
                            latest=lane,
                            observation=value.observation,
                        )
                    if state.complete:
                        break
                return replace(state, pending=())
            finally:
                for task in [stop, *jobs.values()]:
                    task.cancel()
                await asyncio.gather(stop, *jobs.values(), return_exceptions=True)
                self._generation += 1
                self._wake.set()


def repeated(text, prior):
    def compact(value):
        return re.sub(r"[\W_]+", "", value).casefold()

    return any(SequenceMatcher(None, compact(text), compact(s)).ratio() >= 0.9 for s in prior)


class GalaxyWork:
    """Two independent Adhara replicas. Default actions produce local drafts only."""

    def __init__(self, actor, planner):
        self.actor, self.planner = actor, planner
        self.recent_goal = ""
        self.idle_topics = deque(maxlen=16)
        self._reflect = False
        self._locks = {id(c): asyncio.Lock() for c in (actor, planner)}

    async def reply(self, client, query, temperature=0.0):
        async with self._locks[id(client)]:
            job = asyncio.create_task(
                asyncio.to_thread(
                    client.chat,
                    [dict(role="system", content=SYSTEM), dict(role="user", content=query)],
                    max_tokens=40,
                    temperature=temperature,
                )
            )
            try:
                return (await asyncio.shield(job)).text
            except asyncio.CancelledError:
                # Do not re-use a model whose worker still owns its KV state.
                await job
                raise

    @staticmethod
    def context(state):
        return (state.goal + "\n" + ("\n".join(state.notes[-2:] + state.outputs[-2:]))[-480:]).strip()

    async def think(self, state):
        self.recent_goal = state.goal[:180]
        return Outcome(
            await self.reply(
                self.planner,
                self.context(state) + "\n提出一个可行的下一步建议。",
                0.7 if state.notes else 0.0,
            )
        )

    async def act(self, state):
        self.recent_goal = state.goal[:180]
        q = self.context(state)
        if state.outputs:
            q += "\n接着写下一段，不重复。"
        text = await self.reply(self.actor, q, 0.65 if state.outputs else 0.0)
        if repeated(text, state.outputs):
            text = await self.reply(self.actor, state.goal + "\n换个角度，给一个不同的后续。", 0.85)
        # Only report observable properties, never take a draft as proof of correctness.
        if not text.strip() or repeated(text, state.outputs):
            return Outcome(text, observation="执行失败，草稿为空或重复")
        return Outcome(text, observation="已完成一项")

    async def wander(self, ideas):
        self._reflect = not self._reflect
        if self._reflect and self.recent_goal:
            self.idle_topics.append("review")
            return await self.reply(
                self.planner,
                f"回想上一次任务「{self.recent_goal}」。下次可以换一种什么思路？只提一个设想。",
                0.75,
            )
        self.idle_topics.append("imagine")
        seed = random.choice(["海风", "月光", "一封信", "旧城", "钟表", "沙漠", "萤火虫", "茶杯"])
        prior = "" if len(ideas) % 3 else (ideas[-1][-30:] if ideas else "")
        return await self.reply(
            self.planner, f"自由联想：{prior}\n假如{seed}会说话，想象一个新奇的画面。", 0.85
        )
