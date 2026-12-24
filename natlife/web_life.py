"""Single local profile. A private planner and foreground generation run independently."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections import deque
from datetime import datetime
from pathlib import Path

from .autonomy import GalaxyWork, Mode, NeuralPolicy, Outcome, Scheduler, repeated
from .batch_decode import client_for
from .bond_practice import DIRECT
from .bond_practice import SYSTEM as BOND_SYSTEM
from .companion_practice import BINARY
from .conversation_practice import CONTEXT
from .dialogue_focus import (
    CHANGE,
    COMPANY,
    CORRECTION,
    DENY,
    EVIDENCE,
    LISTEN,
    MOVEMENT,
    PAIR,
    REFERENCE,
    dialogue_input,
    relocation,
    subject_boundary,
)
from .distill import messages_to_prompt_ids
from .experience import Experience, normalize
from .experience_eval import CONTROLS
from .galaxy_api import Chat, decode
from .galaxy_runtime import ADAPTERS, EXIT_ROLE, FACTUAL, SOCIAL, Galaxy
from .habits import HabitArbiter, HabitLibrary
from .idle_evidence import ASK_REVIEW, associate
from .life_memory import SENSITIVE, LifeMemory, overview
from .preferences import preference
from .preferences import response as preference_response
from .python_practice import SYSTEM as PYTHON_SYSTEM
from .reaction_practice import SYSTEM as REACTION_SYSTEM
from .respond import Focus, is_bid, is_reaction, performance, performance_input, resolve
from .scenes import dramatic, scene_messages, scene_role
from .situated import Situated

LABELS = {
    "roles": "角色",
    "social": "人格与情绪",
    "context": "项目上下文",
    "skills": "短任务",
    "conversation": "日常理解",
    "memory": "经历回查",
    "personal": "个人技能",
    "scenes": "戏剧角色",
    "python": "Python 草稿",
    "companion": "情感与自我",
    "performance": "角色互动",
    "reaction": "情绪接续",
}
CATEGORIES = [
    ("翻译", r"翻译|译成|译文"),
    ("计算", r"计算|几元|多少[罐个张只元]|等于|[0-9]\s*[-+×*/]"),
    ("改写", r"改写|润色|换个说法"),
    ("概括", r"概括|总结|摘要"),
    ("解释", r"解释|什么意思|如何理解|怎么理解"),
    ("续写", r"续写|接着写|写一段|写一篇"),
    ("核对", r"核对|核实|不一致|冲突"),
    ("规划", r"计划|方案|规划"),
    ("归类", r"分给哪|分类|归类|分派|分配给"),
    ("建议", r"建议|怎么办|怎么做|怎么开始|怎么学|从哪"),
    ("问候", r"你好|在吗|早安|晚上好|晚安"),
]


def family(q):
    return next((k for k, pattern in CATEGORIES if re.search(pattern, q)), "")


def choose(messages, practice=False):
    q = messages[-1]["content"]
    role, _ = scene_role(messages)
    if practice:
        return "skills"
    if performance(role, q):
        return "performance"
    if dramatic(role):
        return "scenes"
    if role or EXIT_ROLE.search(q):
        return Galaxy.prepare(messages)[0]
    if is_reaction(messages):
        return "reaction"
    if is_bid(q):
        return "companion"
    if re.search("python", q, re.I) and re.search("实现|函数|代码|编程|写|算法|求解", q):
        return "python"
    if COMPANY.search(q) or (
        len(messages) > 1 and (DENY.fullmatch(q) or CORRECTION.match(q) or LISTEN.search(q))
    ):
        return "conversation"
    if "项目" in q:
        return "context"
    if family(q) in ("翻译", "计算", "核对", "归类") or FACTUAL.search(q):
        return "skills"
    if re.search(
        "刚才|刚刚|要是|那我|我说的是|我不是|不对[，,]|而是|它在|放在|谁打算|没听懂|不明白|^([?？]+|然后呢|为什么|什么意思|那呢|他呢|她呢)$",
        q,
    ):
        return "conversation"
    if SOCIAL.search(q) or re.search("你叫什|你是誰|我是你的|你能陪", q):
        return "social"
    if re.search(
        "^(请问)?[^，。？]{1,12}(首都|有几|多少钱|多少岁|是多少)|余额|帮我处理一下|把那个|请只|已知|^[a-zA-Z]+_",
        q,
    ):
        return "skills"
    return "conversation"


def event(data):
    return "data: " + json.dumps(data, ensure_ascii=False) + "\n\n"


class WebLife:
    def __init__(self, folder, api, *, idle_seconds=45, threads=2, foreground_slots=None):
        if foreground_slots is not None and foreground_slots < 1:
            raise ValueError("at least one resident foreground model")
        self.foreground_slots = foreground_slots
        self.root = Path(folder)
        self.memory = LifeMemory(self.root)
        self.habits = HabitLibrary(self.root / "habits.sqlite3")
        self.arbiter = HabitArbiter(self.habits)
        self.learner = Experience(
            self.root / "learning", ADAPTERS / "skills36.pt", controls=CONTROLS, threads=threads
        )
        self.api = api
        self.threads = threads
        self.log = deque(maxlen=40)
        self.feedback = {}
        self.local = None
        self.local_path = None
        self.stage = None
        self.repair = {}
        self.idle_seconds = idle_seconds
        self.attended = time.monotonic()
        self.idle_enabled = True
        self.last_steps = []
        self.active = None
        self.manual = None
        self.current_engine = None
        self.plan_lock = asyncio.Lock()
        self.association = None
        self.reviewed = deque(maxlen=3)
        self.learning = False

    async def start(self):
        planner = await asyncio.to_thread(client_for, ADAPTERS / "galaxy24.pt", self.threads)
        self.policy = await asyncio.to_thread(NeuralPolicy, planner)
        self.situated = await asyncio.to_thread(Situated)
        self.work = GalaxyWork(None, planner)
        # A low-memory run shares a bounded cache between dialogue, theatre
        # and all repair adapters. The concurrent planner keeps its own weights.
        self.dialogue = None
        if self.foreground_slots is None:
            self.dialogue = await asyncio.to_thread(client_for, ADAPTERS / "conversation40.pt", self.threads)
        self.idle = Scheduler(
            None, None, None, self.wander, consolidate=self.consolidate, idle_seconds=self.idle_seconds
        )
        await self.idle.__aenter__()
        self.note("就绪", "本机模型已加载")
        return self

    async def close(self):
        if self.manual and not self.manual.done():
            self.manual.cancel()
            await asyncio.gather(self.manual, return_exceptions=True)
        await self.idle.__aexit__(None, None, None)
        self.memory.close()
        self.habits.close()

    def note(self, title, text):
        self.log.append(dict(time=datetime.now().strftime("%H:%M:%S"), title=title, text=text[:220]))

    def status(self):
        self.attended = time.monotonic()
        state = self.learner.state
        index = self.memory.index
        episodes = self.memory.rows("episode")
        concepts = self.memory.rows("concept")
        habits = self.habits.list(scope="web")
        return dict(
            events=list(self.log)[-16:],
            active=self.active,
            self_state=self.situated.info(),
            steps=self.last_steps,
            episodes=[
                dict(id=e.patch_id, day=e.time_ref, text=e.gist, theme=e.metadata["theme"])
                for e in episodes[-40:][::-1]
            ],
            concepts=[dict(day=c.time_ref, text=c.gist) for c in concepts[-15:][::-1]],
            l2=len(episodes),
            l3=len(concepts),
            fast_rows=len(self.memory.cues.rows),
            weights=index["weights"].numel() if index else 0,
            habits=[
                dict(
                    id=h.habit_id,
                    cue=h.cues[0],
                    path=h.path,
                    status=h.status,
                    hits=h.success_count,
                    misses=h.failure_count,
                )
                for h in habits
                if h.status in ("candidate", "active")
            ],
            idle=self.idle_enabled,
            learning=self.learning,
            pending=len(state["pending"]),
            trial=state["canary"]["percent"] if state["canary"] else 0,
            trained=Path(state["active"]) != self.learner_base(),
            version=state["sha256"][:10],
            last=state["history"][-1]["event"] if state["history"] else "",
            error=bool(self.idle.idle_error),
        )

    def learner_base(self):
        return (ADAPTERS / "skills36.pt").resolve()

    async def wander(self, prior):
        if not self.idle_enabled or time.monotonic() - self.attended > 150:
            return ""
        async with self.plan_lock:
            generation = self.idle._generation
            if self.idle._foreground.locked():
                return ""
            seed = self.situated.seed()
            turn = (self.situated.generation, self.situated.turn)
            link = associate(seed, self.memory, recent=self.reviewed) if seed else None
            if link:
                text = link.describe(self.memory)
                if text:
                    self.association = link
                    self.reviewed.append(link.source)
                    self.situated.review_count += 1
                    self.note("空闲核对" if link.conflict else "空闲联想来源", text)
                    return text
            if seed:
                text = await self.work.reply(
                    self.work.planner,
                    f"基于用户刚才的原话「{seed}」，用一句话提出一个相关问题，保留主题，不要臆测。",
                    0.45,
                )
            else:
                self.work.recent_goal = ""
                text = await self.work.wander(())
            if (
                generation != self.idle._generation
                or turn != (self.situated.generation, self.situated.turn)
                or not self.idle_enabled
            ):
                return ""
            if seed:
                text = self.situated.review(seed, text)
                self.note("空闲回顾", text)
            elif text.strip():
                self.situated.wild_count += 1
                self.note("空闲联想", text)
            return text

    def clear_context(self):
        self.association = None
        self.reviewed.clear()
        self.work.recent_goal = ""
        self.situated.clear()
        self.idle.ideas.clear()
        self.log = deque([e for e in self.log if not e["title"].startswith("空闲")], maxlen=40)
        self.last_steps = []

    async def consolidate(self, interrupted):
        if self.learning or not self.idle_enabled or time.monotonic() - self.attended > 150:
            return

        def stop():
            return interrupted() or not self.idle_enabled or self.idle._closed

        changed = self.memory.consolidate()
        if changed:
            self.note("L3 巩固", f"从经历中整理了 {changed} 个日期与主题组合")
        if (
            changed
            or self.memory.index is None
            or self.memory.index["ids"] != [c.patch_id for c in self.memory.rows("concept")[-128:]]
        ):
            data = self.memory.examples()
            if data:
                values = await asyncio.to_thread(self.memory.fit_index, data)
                if not stop() and self.memory.publish(values):
                    self.note(
                        "联想学习",
                        f"训练并保存 {values['weights'].numel():,} 个检索参数，覆盖 {len(values['ids'])} 个主题",
                    )
        if stop():
            return
        state = self.learner.state
        if len(state["pending"]) >= 16 and not state["canary"]:
            self.learning = True
            self.note("个人训练", "已积累足够的核验纠错，开始留出评估与候选训练")
            try:
                result = await self.learner.on_idle(stop)
                if result:
                    self.note(
                        "个人训练",
                        "通过留出与对照检查，进入 10% 试用"
                        if result["event"] == "canary"
                        else "未通过评估，保留上一版",
                    )
                return result
            except InterruptedError:
                self.note("暂停训练", "前台请求优先，下一次空闲再试")
            finally:
                self.learning = False

    async def run_idle(self):
        if self.active or self.learning or self.idle._foreground.locked():
            return
        try:
            version = self.idle._generation
            await self.consolidate(lambda: self.idle._generation != version)
            if self.idle._generation == version:
                idea = await self.wander(tuple(self.idle.ideas))
                if idea:
                    self.idle.ideas.append(idea)
        except (InterruptedError, asyncio.CancelledError):
            pass
        except Exception as exc:
            self.note("空闲任务异常", type(exc).__name__)
            self.idle.idle_error = exc

    def request_idle(self):
        if self.manual and not self.manual.done():
            return
        self.attended = time.monotonic()
        self.idle_enabled = True
        self.idle.idle_error = None
        self.idle._wake.set()
        self.manual = asyncio.create_task(self.run_idle())

    def verify(self, rid, target):
        item = self.feedback.get(rid)
        if not item:
            raise ValueError("该回复已评价或已过期")
        q, answer, lane, version, signature = item
        target = answer if target is None else target.strip()
        if not target or SENSITIVE.search(target):
            raise ValueError("不能保存空白或敏感信息")
        self.feedback.pop(rid)
        good = normalize(target) == normalize(answer)
        if signature:
            self.habits.observe_trace(
                scope="web",
                cues=[signature],
                expert_ids=[list(LABELS).index(lane)],
                success=good,
                verified=True,
                path=lane,
                context_signature=signature,
            )
        if version:
            self.learner.observe(q, answer, target, verified=True, version=version)
        self.note(
            "反馈",
            "已确认这条回复"
            if good
            else "已接收纠错，等待离线验证"
            if version
            else "已降低此路径的可信度",
        )
        return {"skill": bool(version), "good": good}

    async def specialist(self, name):
        # Foreground work is serialized. Bound resident replicas on the 32 GB host.
        if name in self.repair:
            self.repair[name] = self.repair.pop(name)
            return self.repair[name]
        evicted = False
        while len(self.repair) >= (self.foreground_slots or 3):
            self.repair.pop(next(iter(self.repair)))
            evicted = True
        if evicted and self.foreground_slots is not None:
            # Finished async generators can hold the previous model in a cycle.
            import gc

            await asyncio.to_thread(gc.collect)
        self.repair[name] = await asyncio.to_thread(client_for, ADAPTERS / (name + ".pt"), self.threads)
        return self.repair[name]

    async def local_stream(self, client, messages, prompt):
        ids = messages_to_prompt_ids(client.fw.tokenizer, messages)
        limit = min(prompt.limit, client.fw.eff_ctx - len(ids))
        if limit < 1:
            raise ValueError("消息超过模型上下文")
        gen = decode(client.fw, ids, limit, Chat(messages=messages, temperature=prompt.temperature))
        while True:
            delta, reason, count = await asyncio.to_thread(next, gen)
            if delta:
                yield delta, None, None
            if reason:
                yield (
                    "",
                    reason,
                    dict(prompt_tokens=len(ids), completion_tokens=count, total_tokens=len(ids) + count),
                )
                break

    async def scene_stream(self, client, batch, prompt, step):
        # Delay only the prefix that still matches a previous line. Count both decodes.
        prior = next((m["content"] for m in reversed(batch) if m["role"] == "assistant"), "")
        prefix = ""
        possible = len(prior) >= 8
        async for delta, reason, cost in self.local_stream(client, batch, prompt):
            if possible:
                prefix += delta
                if prior.startswith(prefix) and not reason:
                    continue
                if reason and prefix == prior:
                    step("台词复核", "与上一句完全相同，保留角色设定重新生成")
                    yield "", None, cost
                    async for frame in self.local_stream(client, [batch[0], batch[-1]], prompt):
                        yield frame
                    return
                delta = prefix
                possible = False
            yield delta, reason, cost

    async def remote_stream(self, messages, prompt):
        async with self.api() as c:
            async with c.stream(
                "POST",
                "/chat/completions",
                json=dict(
                    model="galaxy-v0.1",
                    messages=messages,
                    temperature=prompt.temperature,
                    max_tokens=prompt.limit,
                    stream=True,
                    stream_options={"include_usage": True},
                ),
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    if line == "data: [DONE]":
                        return
                    frame = json.loads(line[6:])
                    choice = (frame.get("choices") or [{}])[0]
                    yield (
                        choice.get("delta", {}).get("content", ""),
                        choice.get("finish_reason"),
                        frame.get("usage"),
                    )

    async def stream(self, prompt, rid):
        queue = asyncio.Queue()

        async def process():
            try:
                async with self.idle.foreground():
                    await self.interact(prompt, rid, queue.put_nowait)
            except Exception as exc:
                self.note("对话异常", type(exc).__name__)
                queue.put_nowait(dict(problem="这次生成未完成，请重新发送。"))
            finally:
                if self.active == rid:
                    self.active = None
                queue.put_nowait(None)

        job = asyncio.create_task(process())
        try:
            while (frame := await queue.get()) is not None:
                yield event(frame)
            yield "data: [DONE]\n\n"
        finally:
            if not job.done():
                job.cancel()
            await asyncio.gather(job, return_exceptions=True)

    async def interact(self, prompt, rid, emit):
        self.active = rid
        self.last_steps = []
        q = prompt.text.strip()
        msgs = prompt.messages()
        role, _ = scene_role(msgs)
        sensitive = bool(SENSITIVE.search(q))
        scope = prompt.memory and not (role or prompt.practice or sensitive or EXIT_ROLE.search(q))

        def step(title, text):
            entry = dict(title=title, text=text)
            self.last_steps.append(entry)
            self.last_steps = self.last_steps[-10:]
            emit(dict(activity=entry))

        def output(text, reason=None):
            emit(dict(choices=[dict(delta={"content": text}, finish_reason=reason)]))

        step(
            "L1 工作集",
            f"本轮激活 {sum(m['role'] == 'user' for m in msgs) - 1} 轮历史"
            + ("，含角色记录" if role else ""),
        )
        if not role and not prompt.practice and not EXIT_ROLE.search(q):
            scoped = subject_boundary(msgs)
            if scoped != msgs:
                step("话题切换", "已隔离上一话题，仅保留切换后的对话")
                msgs = scoped
                q = msgs[-1]["content"]
                sensitive = bool(SENSITIVE.search(q))
        if scope and ASK_REVIEW.fullmatch(q) and not CHANGE.match(prompt.text.strip()):
            summary = self.association.describe(self.memory) if self.association else ""
            step("联想回查", "已核对仍有效的用户记录" if summary else "没有能核对的来源")
            output(summary or "这轮还没有关联到能核对的旧记录。", "stop")
            emit(dict(source="L1 联想回查"))
            return
        self.association = None
        self.reviewed.clear()
        if not scope or CHANGE.match(prompt.text.strip()):
            self.clear_context()
        focus = Focus(msgs)
        if not role and not prompt.practice and not EXIT_ROLE.search(q):
            focus = resolve(msgs)
            if focus.missing:
                step("问题回查", "当前历史没有可接续的问题")
                output("你希望我回答哪一个问题？请把原问题再发一次。", "stop")
                emit(dict(source="L1 澄清"))
                return
            if focus.style:
                msgs = focus.messages
                q = msgs[-1]["content"]
                if focus.recovered:
                    step("问题回查", "回到上一条用户问题，略过答复格式指令")
                if focus.style == "binary":
                    step("回答格式", "仅回答能或不能")
                if focus.recovered and any(t.private for t in prompt.history):
                    scope = False
        bid = not role and not prompt.practice and is_bid(q)
        if not role and not prompt.practice and not sensitive:
            signal = self.situated.observe(q, store=scope)
            if signal is not None:
                step("情绪线索", self.situated.aim + " · 根据对话估计")
        else:
            signal = None
            self.situated.clear()
        if scope:
            self.work.recent_goal = q[:140]
        else:
            self.work.recent_goal = ""
        if not (role or prompt.practice or sensitive or focus.recovered or bid) and preference(q):
            result = preference_response(q, self.memory.rows("episode") if scope else ())
            if result:
                answer, refs = result
                if refs:
                    step("偏好更新", "对照先前表述 " + refs[0][-8:] + "，按本次表述理解")
                else:
                    step("偏好确认", "保留原句中的否定")
                if scope:
                    ids = self.memory.remember(q)
                    if ids:
                        step("L2 经历", "保存当前表述 " + ids[0][-8:])
                output(answer, "stop")
                emit(dict(source="偏好确认"))
                return
        lookup = q
        if (
            scope
            and prompt.recall_query
            and not SENSITIVE.search(prompt.recall_query)
            and re.match(r"^(?:线索|提示|我记得|好像|似乎|当时|那天|是在|在|查记录|查档|再想想)", q)
        ):
            lookup = prompt.recall_query.rstrip("?？。") + "，线索是" + q.rstrip("。?？") + "？"
            step("继续回忆", "沿用上一轮的日期和主题，补入这次的线索")
        recall = (
            (
                overview(q, prompt.focus or [t.user for t in prompt.history if not t.private])
                or self.memory.recall(lookup)
            )
            if scope and not bid
            else None
        )
        moved = (
            relocation(q, [m["content"] for m in msgs[:-1] if m["role"] == "user"])
            if not role and not prompt.practice
            else None
        )
        if moved and not sensitive and not SENSITIVE.search(moved[0]):
            step("L1 位置更新", "按用户上一条明确位置记录解析指代")
            if scope and not any(t.private for t in prompt.history):
                added = self.memory.remember(q, users=[t.user for t in prompt.history])
                if added:
                    step("L2 经历", "已保存位置变更")
            output(f"你把{moved[0]}移到了{moved[1]}。", "stop")
            emit(dict(source="位置确认"))
            return
        if not role and not prompt.practice and len(msgs) >= 3 and REFERENCE.search(q) and "它" in q:
            last = msgs[-3]["content"]
            if MOVEMENT.fullmatch(last) and not SENSITIVE.search(last):
                step("L1 位置更新", "引用上轮用户陈述")
                output("你刚才说：“" + last + "”", "stop")
                emit(dict(source="L1 位置更新"))
                return
        if recall:
            refs = " · ".join(x[-8:] for x in recall.ids)
            step(recall.kind, f"回查到 {len(recall.ids)} 条来源 " + refs)
            output(recall.text, "stop")
            emit(dict(source=recall.kind))
            return
        if (
            not role
            and family(q) == "续写"
            and re.search("写一段|写一篇", q)
            and not re.search("刚才|前面|之前|这个|上面|根据|接着|继续|关于它|把它", q)
        ):
            msgs = msgs[-1:]
            step("新主题", "独立创作，已分离历史对话")
        lane = choose(msgs, prompt.practice)
        if (
            signal is not None
            and lane == "conversation"
            and re.fullmatch("嗯[。…]*|唉[。…]*|我也不知道[。…]*|不知道说什么[。…]*", q)
        ):
            # For ambiguous interjections, let residual affect choose the support branch.
            lane = "social"
            step("情绪接续", "结合上一轮的情绪估计，优先回应感受")
        self.situated.path = LABELS[lane]
        category = family(q)
        signature = (category + " · " + LABELS[lane]) if category and not role and not sensitive else ""
        habit = (
            self.arbiter.decide(
                [signature],
                scope="web",
                signals={"conflict": bool(re.search("不一致|不对|改错|冲突", q))},
            )
            if signature
            else None
        )
        fast = bool(habit and habit.mode == "habit" and habit.path == lane)
        if fast:
            step("习惯快路由", f"{signature}，已核验 {habit.habit['success_count']} 次")
        step("选择分支", LABELS[lane])
        version = None
        client = None
        prepared = msgs
        if lane == "reaction":
            client = await self.specialist("reaction48")
            prepared = [dict(role="system", content=REACTION_SYSTEM), dict(role="user", content=q)]
            step("情绪接续", "上文是对话中的情感提问，未指定角色")
        elif lane == "performance":
            client = await self.specialist("beat44")
            prepared = performance_input(role, msgs)
            step("角色持续", "保留当前角色，不根据模型上一条回复退出")
        elif lane == "companion":
            client = await self.specialist("companion52")
            suffix = {"direct": DIRECT, "binary": BINARY}.get(focus.style, "")
            prepared = [dict(role="system", content=BOND_SYSTEM + suffix), dict(role="user", content=q)]
        elif lane == "python":
            client = await self.specialist("python40")
            prepared = [dict(role="system", content=PYTHON_SYSTEM), dict(role="user", content=q)]
            step("代码草稿", "本机独立生成，尚未运行或验证")
        elif lane == "scenes":
            prepared = scene_messages(msgs)
            if self.foreground_slots is not None:
                client = await self.specialist("scenes44")
            else:
                if self.stage is None:
                    step("角色", "正在载入戏剧角色权重")
                    self.stage = await asyncio.to_thread(client_for, ADAPTERS / "scenes44.pt", self.threads)
                client = self.stage
        elif lane == "conversation":
            repair, msgs = dialogue_input(msgs)
            if repair:
                weight = (
                    "repair52"
                    if COMPANY.search(q)
                    or PAIR.match(q)
                    or (EVIDENCE.search(q) and not msgs[-2]["content"].startswith("你"))
                    else "repair44"
                )
                client = await self.specialist(weight)
                step("多轮接续", "使用对话修正与指代分支")
            else:
                client = self.dialogue if self.dialogue is not None else await self.specialist("conversation40")
            prepared = [dict(role="system", content=CONTEXT)] + [
                m for m in msgs if m["role"] != "system"
            ]
        elif lane == "skills":
            prepared = [dict(role="user", content=q)]
            version = self.learner.route(rid)
            if version != str(self.learner_base()):
                if version != self.local_path:
                    self.local = await asyncio.to_thread(client_for, Path(version), self.threads)
                    self.local_path = version
                client = self.local
                step("个人技能", "使用已核验的本地候选或正式版本")
        elif lane == "social" and not role and not EXIT_ROLE.search(q):
            prepared = [dict(role="user", content=q)]
        mode = prompt.mode
        adaptive = (
            mode == "auto"
            and not (role or prompt.practice)
            and bool(
                re.search(
                    r"(请|你|^)(?:一直|持续|不停地|不断)(?:想|思考|构思|写|做|执行|创作|边想边做|生成|工作)",
                    q,
                )
            )
        )
        if adaptive:
            from .autonomy import State

            async with self.plan_lock:
                await asyncio.to_thread(self.policy, State(q))
            mode = "adaptive"
            step("模型调度", "连续自主模式，每次根据结果重新选择，点击停止可打断")
        if mode == "auto":
            if prompt.practice or fast or role or lane in ("companion", "reaction", "python"):
                mode = "act"
            else:
                from .autonomy import State

                async with self.plan_lock:
                    choice = await asyncio.to_thread(self.policy, State(q))
                mode = "plan" if choice == Mode.THINK else "both" if choice == Mode.BOTH else "act"
                step(
                    "模型调度",
                    {"plan": "先拟计划再回答", "both": "规划与生成并行", "act": "直接回答"}[mode],
                )
        running = mode in ("think", "write", "parallel", "adaptive")
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        final_reason = "stop"

        async def think(state):
            step("构思", "正在生成一条简短行动建议")
            async with self.plan_lock:
                old_goal = self.work.recent_goal
                try:
                    note = await self.work.think(state)
                finally:
                    self.work.recent_goal = old_goal
            step("构思草稿", note.text[:120] or "未产生建议")
            return note

        async def act(state):
            nonlocal final_reason
            batch = list(prepared)
            if state.outputs:
                batch.extend(
                    [
                        dict(role="assistant", content=state.outputs[-1][-360:]),
                        dict(role="user", content="接着上一段继续，不重复。"),
                    ]
                )
            if state.notes and (running or re.search("写|计划|方案|规划|分析", q)):
                batch.insert(
                    0,
                    dict(
                        role="system",
                        content="可选的草稿建议，结合用户要求核实后再用：" + state.notes[-1][:120],
                    ),
                )
            step("执行", "正在生成下一段" if state.outputs else "正在生成回复")
            if state.outputs:
                output("\n\n")
            chunks = []
            if lane == "scenes" and not state.outputs:
                source = self.scene_stream(client, batch, prompt, step)
            elif client:
                source = self.local_stream(client, batch, prompt)
            else:
                source = self.remote_stream(batch, prompt)
            async for delta, reason, cost in source:
                if delta:
                    chunks.append(delta)
                    output(delta)
                if reason:
                    final_reason = reason
                if cost:
                    for k in usage:
                        usage[k] += cost.get(k, 0)
            text = "".join(chunks)
            bad = not text.strip() or repeated(text, state.outputs)
            step("结果检查", "空白或重复，需调整" if bad else f"已生成 {len(text)} 个字符")
            return Outcome(text, observation="执行失败" if bad else "已完成一项")

        def scheduling(state):
            if adaptive:
                return self.policy(state)
            if not running and state.outputs and (mode != "both" or state.notes):
                return Mode.DONE
            if mode == "plan":
                return Mode.ACT if state.notes else Mode.THINK
            return {
                "act": Mode.ACT,
                "think": Mode.THINK,
                "write": Mode.ACT,
                "both": Mode.BOTH,
                "parallel": Mode.BOTH,
            }[mode]

        engine = Scheduler(scheduling, think, act, None)
        self.current_engine = engine
        try:
            state = await engine.run(q, max_starts=None if running else 2)
        finally:
            self.current_engine = None
        spans = list(engine.spans)
        if mode == "both":
            overlap = max(0, min(s.ended for s in spans) - max(s.started for s in spans))
            step("并行实测", f"两路重叠 {overlap:.2f} 秒")
        if running:
            if state.outputs:
                emit(dict(usage=usage, source=LABELS[lane]))
            else:
                output("本次仅构思，活动记录见上方。", "stop")
            step("已停止", "持续任务已停止")
            return
        if not state.outputs:
            return
        answer = state.outputs[-1]
        if scope and answer and not focus.recovered and lane not in ("companion", "reaction"):
            visible = []
            for t in reversed(prompt.history):
                if t.private:
                    break
                visible.insert(0, t.user)
            added = self.memory.remember(q, users=visible)
            if added:
                step("L2 经历", f"保存 {len(added)} 条用户陈述，可查看与遗忘")
        if (
            not sensitive
            and not role
            and not focus.recovered
            and answer.strip()
            and not SENSITIVE.search(answer)
        ):
            if version or signature:
                self.feedback[rid] = (q, answer, lane, version, signature)
                if len(self.feedback) > 128:
                    self.feedback.pop(next(iter(self.feedback)))
                emit(dict(feedback=rid, can_train=bool(version)))
        emit(dict(usage=usage, source=LABELS[lane]))
        output("", final_reason)
        self.note(
            "对话完成",
            f"{LABELS[lane]} · 输入 {usage['prompt_tokens']}，输出 {usage['completion_tokens']} tokens",
        )
