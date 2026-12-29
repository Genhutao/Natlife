"""Independent, interruptible attention over immutable, bounded N1 state.

Only completed observations and clearly marked fiction are delivered. This lane
cannot write an observation, train a personal row, or send dialogue. Only the
existing initiative system can emit an unsolicited reply or act in the world.
"""

import asyncio
import time
from dataclasses import dataclass, replace

import torch
from fastapi.concurrency import run_in_threadpool

from .deliberation import QUERIES, codeword
from .growth_language import EDGES, QUESTIONS
from .initiative_model import MODES, PACE, SAY, features
from .mental_pace import Pulse, choose
from .reactivation import MAX_STEPS, Effort, Recollection, sources, substantiated
from .reverie import Published

READ_AS = dict(zip(EDGES, ("where", "where", "keeper", "kind", "purpose", "property"), strict=True))
RUNS = {"low": (0.24, 4.8, 30.0), "normal": (0.60, 2.6, 16.0), "deep": (1.0, 1.3, 9.0)}
NAMES = {
    "association": "串联线索",
    "verification": "核对来源",
    "counterfactual": "检查经验依赖",
    "emotion": "分辨情绪",
    "agency": "检查行动",
    "focus": "短时专注",
    "forecast": "评估下一步",
    "imprint": "检查积累",
    "commitment": "分辨说法与事实",
    "conflict": "核对变更",
    "quiet": "静候线索",
    "recollect": "深入回忆",
    "episode": "换线索回忆",
}
FOCUS_NOTES = {
    "definition": (
        "正在核对一个概念定义问题：需要确认词义，不能把它误当成我的喜好或经历。目前没有可靠定义，先不猜。",
        "继续想这个定义问题：我手里缺少可核实的解释。若没有新线索，保持未知，等你补充例子或上下文。",
        "再检查一遍：这句话问的是概念本身，不是让我给自己套某种性格或偏好。",
        "把问题留在这里：概念含义尚未核实，不把不知道说成知道。",
    ),
    "definition_follow": (
        "还在追同一个概念定义：先确认原对象，再想能不能概括；目前掌握不足。",
        "这一步是把定义压短，但缺少可靠词义时不能假装能概括。",
        "继续核对概念：如果举例或上下文不够，就保留“不知道”这一边界。",
        "再看这层追问：它没有变成新话题，仍在问同一个对象的含义。",
    ),
    "identity": (
        "正在想一个关于我身份或样子的问题：这是开放描述，不是既定设定。",
        "再核对：我可以表示不确定，也可以反问你想了解哪方面，不替自己编固定人设。",
        "继续理解语义：问的是我是什么样的人或模型，不需要硬给一个标准答案。",
        "保持开放：不把任何性格标签写成既定事实。",
    ),
    "character": (
        "正在想一个关于性格的问题：我能理解它，但没有被规定好的性格答案。",
        "再检查：如果没有长期经历支撑，就不把某种性格说成固定人设。",
        "继续拆语义：这问的是我的性格，不是词典定义，也不是让我立刻表演某种人格。",
        "保持开放：可以承认不知道或反问，不替自己填固定答案。",
    ),
    "interest": (
        "正在想一个关于兴趣或爱好的问题：目前没有从长期经历形成可核实的固定爱好。",
        "再检查一遍：不能因为某个功能词或话题标签就替自己定一种人设或兴趣。",
        "保持开放：答案不能靠预设人格填写，可以承认不确定或反问。",
        "继续理解问题本身，不把某种活动偏好写成既定事实。",
    ),
    "preference": (
        "正在想一个关于喜好的问题：我理解这层意思，但没有可靠的长期依据。",
        "再核对：喜好不能从一次提问自动推出，也不套固定人设。",
        "继续分辨：这是对某类对象的偏好询问，可以承认不确定或反问。",
        "保持语义边界，不把猜测变成固定品味。",
    ),
    "self_judgement": (
        "正在想一个关于我自己的评价问题：比如是否聪明或幽默，它问的是判断，不是事实标签。",
        "再核对：我没有必要给自己一个固定评分，可以承认不确定。",
        "继续分清评价维度：这是自我认知问题，不等于可以直接证明的能力或性格。",
        "保持开放：不预设自己一定好或一定不好。",
    ),
    "self_question": (
        "正在想一个关于我自己的开放问题：它问的是理解和设想，没有预设的人格答案。",
        "再核对一次：我没有被设定必须给出某种性格或偏好，可以先说不知道，也可以反问。",
        "这个问题涉及自我描述，现有线索只够确认语义，不能把它写成既定事实。",
        "保持开放：不替自己填固定答案，也不把提问误当成命令。",
    ),
    "hypothetical_self": (
        "正在想这个反事实：假如我变成人类，会希望成为怎样的人。它是开放设想，不是事实陈述。",
        "检查这层假设：前提不是现实身份，也没有规定好的性格答案。",
        "继续拆解：前半句是条件，后半句是开放的人格设想；先不替自己选答案。",
        "保持语义边界：可以表示不知道或反问，不把具体人格当成必须。",
    ),
    "comparison": (
        "正在比较两个对象：需要先分清它们是什么，再看相同点、不同点或关系。",
        "再核对比较句：对象和比较关系要分开，不能把比较问题误记成个人经历。",
        "继续想这个比较：我目前只能确认问题结构，缺少可核实材料就不选边。",
        "回看这层意思：问题是两者之间的关系，不是让我凭喜好回答。",
    ),
    "repair": (
        "正在回到上一句做语义拆解：先分清条件、被问对象和实际请求。",
        "再看一遍原意：不能根据个别词跳去回答别的主题。",
        "继续核对：上一句需要的是理解或解释，不是新增事实记录。",
        "把原句拆开：先确认前提和问题类型，再决定该怎么回应。",
    ),
    "preference": (
        "正在区分偏好陈述和事实：单次经历不等于长期习惯，明确说过的喜好才写入。",
        "再核对这层偏好：需要看是谁说的、是否被纠正，以及有没有重复经历支撑。",
        "继续想：偏好不能被猜测替代，也不能从疑问句中自动推出来。",
        "把语义分开：这是关于喜好或选择的问题，先确认对象和说话人。",
    ),
    "links": (
        "正在想一个关于兴趣或偏好的开放问题：还没有从长期经历形成可核实的固定爱好。",
        "再检查一遍：不能因为“寻找联系”这个功能词就替自己定一种人设或爱好。",
        "保持开放：可以承认不知道，也可以反问你想了解哪方面。",
        "继续理解问题本身，不把某种活动偏好写成既定事实。",
    ),
    "stories": (
        "正在想一个关于故事偏好的问题：我能理解它，但不能预设自己一定喜欢某种类型。",
        "再核对：这是偏好询问，不是让我立刻编一个故事或声称已有固定品味。",
        "继续留意：如果没有长期经历支撑，就保持不确定。",
        "把语义放回偏好问题本身，不套固定人设。",
    ),
    "aspiration": (
        "正在想一个关于方向和愿望的开放问题：这是设想，不是已被规定的答案。",
        "再核对：可以讨论希望成为怎样的人，但不替自己预设固定人格。",
        "继续拆：问题问的是愿望或方向，不需要编造现实经历。",
        "保持开放，不把某种性格或目标硬说成必须属于我。",
    ),
    "continuity": (
        "正在核对我的学习或记忆能力：要按实际验证过的功能回答，不夸大。",
        "再想一遍：跨对话保留、经验内化和上下文记忆需要分开看证据。",
        "继续检查能力边界：能理解语义不等于已经完成真实训练或长期记忆。",
        "把问题留在这里，等有可核实的经验或测试结果再更新判断。",
    ),
}
FOLLOW_NOTES = (
    "再复核一轮：没有新的外部证据时，继续保持未决，不把猜测写成结论。",
    "换一个方向检查：有没有把前提、现实事实、转述和偏好混在同一层？",
    "继续核对缺口：我缺的是定义、观察记录、长期经历，还是连问题对象都还没确认？",
    "检查回答边界：哪些部分只能确认语义，哪些部分可以承认不知道或邀请补充？",
)


@dataclass(frozen=True)
class Item:
    kind: str
    key: tuple = ()
    query: str = ""
    turn: int = 0
    salience: float = 0.5
    confidence: float = 0.95
    unresolved: bool = False
    conflict: bool = False
    parent: tuple = ()
    step: int = 0
    evidence: tuple = ()


@dataclass(frozen=True)
class Context:
    day: int
    turn: int
    acquired: object
    drive: object
    affect: object
    role: str
    mood: str
    present: bool
    opened: bool
    doing: bool
    pending: bool
    device: tuple
    agenda: tuple
    seen: tuple = ()
    topic: str = ""
    recall: Recollection | None = None
    episode: object = None
    progress: tuple = ()


def freeze(c, day, out, previous=None):
    """Extract concepts, ownership slots and latent state. Never keep the utterance or output text."""
    from .live_activity import pending_plan

    ordinal = day.toordinal()
    a = c.acquired.attention
    memory = c.acquired.memory
    attention = []
    add = attention.append
    activity = out.get("focus") or {}
    for cue in (a.open_request, a.question, a.recent):
        if not cue or cue.day != ordinal or c.turn - cue.turn > 3 or not cue.subject:
            continue
        query = READ_AS.get(cue.act, cue.act)
        if query not in QUESTIONS:
            continue
        if any(x.key == cue.subject and x.query == query for x in attention):
            continue
        proof = activity.get("provenance") or {}
        partial = cue == a.open_request or activity.get("evidence") in ("partial", "unknown")
        clash = bool(proof.get("alternatives") or proof.get("revised"))
        item = Item("association", cue.subject, query, cue.turn, 0.95, 0.99, partial, clash)
        add(item)
        add(replace(item, kind="verification", salience=0.83))
        if (
            cue == a.question
            and cue.turn == c.turn
            and activity.get("evidence") in ("partial", "unknown")
            and not a.recall
            and not out.get("tick")
            and getattr(c.system.learning.graph, "reactivation", None) is not None
            and any(
                cue.subject in table
                for table in (memory.index.live, memory.index.archived, memory.index.durable)
            )
        ):
            add(replace(item, kind="recollect", salience=0.99, step=1))
        if clash:
            add(replace(item, kind="conflict"))
        if (
            any(row.key == cue.subject for row in memory.bindings)
            or activity.get("evidence") == "inferred"
        ):
            add(replace(item, kind="counterfactual", salience=0.76))
        if any(row.key == cue.subject for row in memory.drafts):
            add(replace(item, kind="imprint", salience=0.87))

    if out.get("style") == "outcome" and getattr(c, "outcome_state", None):
        op = out["operation"]
        sources = set(op["sources"])
        rows = tuple(r for r in c.outcome_state.rows if r.turn in sources)
        if rows and op.get("action") in ("recommend", "compare"):
            add(
                Item(
                    "counterfactual",
                    query="outcome",
                    step=int(op["action"] == "compare"),
                    turn=c.turn,
                    salience=0.98,
                    confidence=op["confidence"],
                    conflict=op["status"] == "conflict",
                    unresolved=not op["known"],
                    evidence=rows,
                )
            )
    if out.get("style") in ("place", "claim"):
        scope = out["style"]
        state = getattr(c, scope + "_state", None)
        if state and state.day == ordinal and state.pointed == c.turn:
            rows = getattr(state, "inspected", ()) or tuple(
                r for r in state.rows if r.key == state.focus
            )
            if rows:
                op = out.get("operation") or {}
                add(
                    Item(
                        "commitment",
                        query=scope,
                        turn=c.turn,
                        salience=0.95,
                        confidence=op.get("confidence", 0.90),
                        unresolved=not op.get("known"),
                        conflict=bool(op.get("conflict")),
                        evidence=rows,
                    )
                )
    affect = c.affect_trace
    if affect and affect.day == ordinal and any(affect.citations[:2]):
        latest = max(affect.stamped[:2])
        if 0 <= c.turn - latest <= 2 and (out.get("affective", {}) or {}).get("active"):
            add(
                Item(
                    "emotion",
                    turn=latest,
                    salience=0.98,
                    conflict=any(len(x) > 1 for x in affect.citations[:2]),
                )
            )
    pending = pending_plan(c)
    semantic_op = out.get("operation") or {}
    focus_info = out.get("focus") or {}
    open_semantics = (
        semantic_op.get("answered") is False
        or focus_info.get("evidence") in ("partial", "unknown")
        or out.get("style") in ("definition", "definition_follow", "self_question",
                                "hypothetical_self", "comparison", "repair")
    )
    dev = out.get("device") or {}
    device = (dev.get("action"), dev.get("status")) if dev else ()
    if device:
        add(Item("agency", turn=c.turn, salience=0.94, unresolved=c.simulation is not None))
    if c.turn and (pending or a.previous or getattr(c, "subject", None)):
        add(Item("focus", turn=c.turn, salience=0.90 if (pending or open_semantics) else 0.73,
                 unresolved=pending or open_semantics))
    elif c.turn:
        # Every accepted conversation turn leaves a lightweight resident theme.
        # It grounds background thought even when no question remains open;
        # it grants no permission to speak and stores no utterance text.
        add(Item("focus", turn=c.turn, salience=0.90 if open_semantics else 0.48,
                 unresolved=open_semantics))
    if c.drive is not None:
        add(Item("forecast", turn=c.turn, salience=0.60, unresolved=pending))
    # Silent action ticks carry progress forward. A fresh input establishes
    # a new attention scope even if the last message had many high scores.
    same = bool(
        previous and previous.turn == c.turn and not out.get("corrected") and previous.day == ordinal
    )
    episode = None
    if getattr(c, "diary", None) is not None:
        from .occasion_review import task

        episode = task(c, ordinal, out, previous.episode if same else None)
        if episode and not episode.complete:
            latest = (
                next((x for x in reversed(previous.agenda) if x.kind == "episode"), None)
                if same
                else None
            )
            attention.insert(
                0, latest or Item("episode", turn=c.turn, salience=0.99, unresolved=True, step=1)
            )
    if same:
        attention.extend(
            x
            for x in previous.agenda
            if x.kind in ("emotion", "imprint", "counterfactual", "recollect", "commitment") or x.parent
        )
    semantic_topic = semantic_op.get("category") or semantic_op.get("event") or ""
    topic = (
        activity.get("topic", "")
        or (previous.topic if same else "")
        or (semantic_topic if semantic_topic in FOCUS_NOTES else "")
        or semantic_topic
        or out.get("style")
        or ""
    )
    return Context(
        ordinal,
        c.turn,
        c.acquired,
        c.drive,
        affect,
        c.active_role,
        out.get("mood", "neutral"),
        c.cue is not None or c.concepts.state is not None,
        c.open,
        c.simulation is not None,
        pending,
        device,
        tuple(dict.fromkeys(attention))[:16],
        previous.seen if same else (),
        topic,
        a.recall,
        episode,
        previous.progress if same else (),
    )


def fields(x, frame, level, busy):
    seen = frame.seen.count(x)
    age = min(4, frame.turn - x.turn)
    cost = {
        "counterfactual": 0.72,
        "association": 0.4,
        "recollect": 0.65 + 0.045 * x.step,
        "episode": 0.57 + 0.035 * x.step,
        "verification": 0.53,
        "imprint": 0.18,
        "conflict": 0.64,
        "forecast": 0.20,
        "agency": 0.30,
    }.get(x.kind, 0.15)
    return [
        0.97 - 0.12 * age,
        x.salience,
        float(x.unresolved),
        float(x.conflict),
        0.0 if seen else 1.0,
        x.confidence,
        cost,
        RUNS[level][0],
        float(busy),
        x.salience,
        float(age < 4),
    ]


def references(path):
    extra = tuple(i for pair in (path.trend or {}).get("turns", ()) for i in pair)
    return tuple(dict.fromkeys((*path.sources, *path.evidence.support, *extra)))


def inspect(item, frame, system):
    """Produce small, externally checkable observations of actual state."""
    if item.kind == "counterfactual" and item.query == "outcome":
        from .outcome_memory import rank
        from .outcome_runtime import ASPECT_LABELS

        # Only recompute with the same addressed rows. Neither comparison
        # mutates the profile or gives the learner extra evidence.
        learner = system.outcomes.optimizer
        args = learner, graph, item.evidence, 2 if item.step else 0, frame.turn, frame.day
        full = rank(*args)
        removed = rank(*args, without="weights")
        criterion = ASPECT_LABELS[item.evidence[0].aspect]
        changed = bool(full.word and not removed.word)
        days = len({d for v in full.votes for d, _, _ in v.row.history})
        if changed:
            line = f"复核了 {days} 天的{criterion}反馈。把选择权重暂时置零后，原先的建议无法得出。"
        else:
            line = f"复核了 {days} 天的{criterion}反馈，仍缺少形成明确偏好的依据。"
        return (
            line,
            full.sources(),
            (),
            dict(
                days=days,
                choice_depends_on_weights=changed,
                directions=[round(v.value, 4) for v in full.votes],
                control=[round(v.value, 4) for v in removed.votes],
            ),
        )
    if item.kind == "commitment":
        from .claims import FACT
        from .claims_dynamics import judge
        from .claims_runtime import unique

        layer = system.places if item.query == "place" else system.claims
        records = judge(layer.temporal, item.evidence)
        active = [j for j in records if j.status != "inactive"]
        known = [
            j.record
            for j in active
            if j.record.mode in FACT and not j.record.chain and j.status in ("established", "attributed")
        ]
        options = [
            j.record
            for j in active
            if j.status in ("hypothetical", "believed", "hearsay", "speculative")
        ]
        distinct = len({r.value for r in known})
        if distinct > 1:
            line = f"有 {distinct} 个不同的直接说法，还不能确定以哪个为准。"
        elif distinct:
            line = f"找到 {len(known)} 条仍有效的直接记录。"
        elif any(j.status == "withdrawn" for j in active):
            line = "原先的说法已撤回，没有可用的直接记录。"
        else:
            line = "目前缺少能确定结果的直接记录。"
        if options:
            line += f"另有 {len(options)} 条看法、转述或假设，已分开核对。"
        refs = unique([j.record for j in active])
        return (
            line,
            refs,
            (),
            dict(
                active=len(active),
                direct=len(known),
                alternatives=len(options),
                inactive=len(records) - len(active),
            ),
        )
    if item.kind == "forecast":
        x = features("idle", frame.mood, frame.role, frame.present, "none", "wait", frame.opened)
        y = system.controller(torch.tensor([[x]]), frame.drive)
        action = MODES[int(y.mode.argmax())]
        pace = PACE[int(y.pace.argmax())]
        speech = SAY[int(y.say.argmax())]
        result = {"think": "继续回顾", "act": "继续执行", "both": "同时回顾和行动", "wait": "暂时等待"}[
            action
        ]
        line = "下一步倾向于" + result + "。"
        if not frame.opened:
            line = "这轮没有待补充的内容。"
        return (
            line,
            (frame.turn,),
            (),
            {"forecast": action, "pace": pace, "speech_candidate": speech != "quiet"},
        )
    if item.kind == "emotion":
        from .affective_bridge import NAMES as AFFECT
        from .affective_memory import FEELINGS, N

        trace = frame.affect
        items = []
        refs = []
        for k, label in enumerate(("你", "对方")):
            values = trace.rows[0, k * N : (k + 1) * N]
            mood = FEELINGS[int(values.argmax())]
            if mood in AFFECT and trace.citations[k] and float(values.max()) >= 0.6:
                items.append(label + "可能感到" + AFFECT[mood])
                refs.extend(trace.citations[k])
        return (
            ("，".join(items) + "。" if items else "当事人的情绪还不明确。"),
            tuple(dict.fromkeys(refs)),
            (),
            {},
        )
    if item.kind == "agency":
        return (
            (
                "模拟任务仍在进行，已收到上一步的反馈。"
                if frame.doing
                else "模拟任务已经结束，已核对最后一次反馈。"
            ),
            (),
            (),
            {"receipt": list(frame.device)},
        )
    if item.kind == "focus":
        a = frame.acquired.attention
        if a.open_request and not frame.recall:
            return (
                "还有一条关于「" + codeword(a.open_request.subject) + "」的线索没有补全。",
                (a.open_request.turn,),
                (),
                {},
            )
        if frame.pending:
            return "还有一项待处理的内容，是否接着说由发言模型决定。", (frame.turn,), (), {}
        notes = FOCUS_NOTES.get(frame.topic)
        if notes:
            progress = dict(frame.progress)
            stage = progress.get(item, sum(1 for seen in frame.seen if seen == item))
            if stage < len(notes):
                line = notes[stage]
            else:
                cycle = (stage - len(notes)) // len(FOLLOW_NOTES)
                follow = FOLLOW_NOTES[(stage - len(notes)) % len(FOLLOW_NOTES)]
                prefix = "继续复核" if cycle == 0 else f"第 {cycle + 1} 轮复核"
                line = prefix + "。" + follow + " " + notes[stage % len(notes)]
            return (
                line,
                (frame.turn,),
                (),
                {"stage": stage, "cycle": stage // len(notes), "topic": frame.topic},
            )
        from .deliberation import SUBJECT

        label = SUBJECT.get(frame.topic)
        if label:
            stage = sum(1 for seen in frame.seen if seen == item)
            forms = (
                "目前的理解是，" + label + "。继续核对，不急着下结论。",
                "再想一遍，" + label + "。缺少新证据时先保留这个问题。",
                "正在回看当前线索：" + label + "。不把猜测当成事实。",
                "持续关注：" + label + "。等更多上下文再更新判断。",
            )
            return forms[stage % len(forms)], (frame.turn,), (), {"stage": stage % 4}
        return (
            "本轮的短时关注点仍然有效；我在继续核对语义和已有线索。",
            (frame.turn,),
            (),
            {},
        )
    graph = system.learning.graph
    memory = frame.acquired.memory
    subject = codeword(item.key)
    if item.kind == "imprint":
        for r in memory.drafts:
            if r.key == item.key and READ_AS[EDGES[r.relation]] == item.query:
                count = len(r.witnesses)
                return (
                    f"「{subject}」的{QUERIES[item.query]}在 {count} 个日期有过记录，仍是临时权重。",
                    tuple(w.turn for w in r.witnesses),
                    (),
                    {"norm": round(float(r.matrix.norm()), 5)},
                )
        return "这项观察已经离开临时权重区。", (), (), {}
    extra_args = {}
    if frame.recall and frame.recall.key == item.key and frame.recall.query == item.query:
        extra_args["effort"] = frame.recall.effort
    path = graph.query(memory, item.key, item.query, frame.day, **extra_args)
    sources = references(path)
    ev = path.evidence
    detail = dict(
        routes=len(ev.routes),
        alternatives=len(ev.alternatives),
        revised=len(ev.revised),
        bounded=ev.bounded,
    )
    if item.kind == "conflict":
        refs = tuple(
            dict.fromkeys((*sources, *ev.revised, *(i for route in ev.alternatives for i in route)))
        )
        if ev.alternatives:
            return f"「{subject}」有不同的关联结果，不能把所有路径当成相互印证。", refs, (), detail
        if ev.revised:
            return f"「{subject}」有 {len(ev.revised)} 条旧记录已被后续信息修正。", refs, (), detail
        return f"本次读取没有发现「{subject}」的冲突记录。", sources, (), detail
    if item.kind == "counterfactual":
        control = graph.query(memory, item.key, item.query, frame.day, without="weight", **extra_args)
        changed = bool(path.value and path.value != control.value)
        line = f"在副本中停用个人权重后，「{subject}」的{QUERIES[item.query]}" + (
            "无法得到相同结果。" if changed else "没有变化。"
        )
        return line, sources, (), dict(detail, weight_dependent=changed)
    if item.kind == "verification":
        if not sources:
            return (
                f"没有找到能核实「{subject}」的{QUERIES[item.query]}的记录。",
                (item.turn,),
                (),
                detail,
            )
        if path.guessed:
            line = f"「{subject}」的这项推测来自同类经验，缺少直接观察。"
        elif not path.settled:
            line = f"关于「{subject}」的线索还不完整，不能确定最终答案。"
        elif ev.bindings:
            line = f"「{subject}」的结论使用了跨日权重，可以追溯到 {len(sources)} 条记录。"
        elif len(ev.routes) > 1:
            line = f"有 {len(ev.routes)} 条路径都指向「{path.value}」。"
        else:
            line = f"核到了 {len(sources)} 条来源，涉及「{subject}」的{QUERIES[item.query]}。"
        return line, sources, (), detail
    words = tuple(codeword(k) for k in path.words)
    if path.settled and words:
        trail = " → ".join((subject, *words))
        line = ("从当前线索读到" if not item.parent else "关联到") + "「" + trail + "」。"
    elif path.guessed:
        line = f"根据同类经验，「{subject}」的{QUERIES[item.query]}可能是「{path.value}」。"
    elif words:
        line = f"从「{subject}」追到「{words[-1]}」，还缺下一条线索。"
    else:
        line = f"「{subject}」的{QUERIES[item.query]}还没有可确认的记录。"
    extra = []
    # Grow the agenda along real edges only. No newly imagined facts enter the graph.
    if not item.parent and path.words:
        for word in path.words[:3]:
            if word == item.key:
                continue
            for k in (*memory.bindings, *memory.drafts):
                if k.key == word:
                    extra.append(
                        Item(
                            "association",
                            word,
                            READ_AS[EDGES[k.relation]],
                            item.turn,
                            0.56,
                            0.83,
                            parent=item.key,
                        )
                    )
    return line, sources or (item.turn,), tuple(extra[:3]), detail


def recall_one(item, frame, system, level):
    """Expose only observations from one progressively more expensive read."""
    graph = system.learning.graph
    effort = Effort(item.step, RUNS[level][0])
    path = graph.query(frame.acquired.memory, item.key, item.query, frame.day, effort=effort)
    cited = sources(path)
    subject = codeword(item.key)
    proof = None
    extras = ()
    route = tuple(codeword(k) for k in (item.key, *path.words))
    if substantiated(path):
        trail = " → ".join(route)
        line = f"第 {item.step} 轮找回当时的记录「{trail}」。"
        proof = Recollection(item.key, item.query, item.turn, frame.day, effort, cited)
    elif path.evidence.alternatives or path.evidence.bounded:
        line = f"「{subject}」的来源存在冲突或缺口，暂时无法确认。"
    elif item.step >= MAX_STEPS:
        line = f"已完成 {item.step} 轮回顾，仍不能确认「{subject}」的{QUERIES[item.query]}。"
    else:
        extras = (replace(item, step=item.step + 1),)
        if path.words and not path.settled:
            line = f"第 {item.step} 轮从「{subject}」追到「{route[-1]}」，还缺可靠的后续记录。"
        else:
            line = f"第 {item.step} 轮回顾仍不足以确认「{subject}」的{QUERIES[item.query]}。"
    refs = tuple(dict.fromkeys((item.turn, *cited)))
    details = dict(
        step=item.step, energy=effort.energy, confirmed=bool(proof), routes=len(path.evidence.routes)
    )
    return replace(frame, recall=proof), (line, refs, extras, details)


@dataclass(frozen=True)
class Proposal:
    epoch: int
    frame: Context

    def attach(self, c, day, stream, auto):
        # Called by the sole conversation writer. A queued item is not a
        # permission to speak. It can offer the question to the idle policy.
        f = self.frame
        if f.episode and f.episode.complete:
            from .occasion_review import attach

            return bool(
                stream.ready
                and self.epoch == stream.epoch
                and stream.level != "off"
                and attach(f.episode, c, day, auto)
            )
        proof = f.recall
        if not (
            stream.ready
            and self.epoch == stream.epoch
            and stream.level != "off"
            and f.acquired is c.acquired
            and f.turn == c.turn
            and f.day == day.toordinal()
            and proof
            and proof.matches(c.acquired.attention.question, f.day, f.turn)
        ):
            return False
        a = c.acquired.attention
        can_propose = (
            auto and c.open and c.floor_action == "pass" and a.candidate is None and c.simulation is None
        )
        focus = replace(
            a, open_request=None, recall=proof, candidate=a.question if can_propose else a.candidate
        )
        c.acquired = replace(c.acquired, attention=focus)
        return can_propose


def clear_recall(c, *, forget):
    if getattr(c, "diary", None) is not None:
        from .occasion_review import cancel

        cancel(c)
    a = c.acquired.attention
    if a.recall:
        focus = replace(a, candidate=None, recall=None if forget else a.recall)
        c.acquired = replace(c.acquired, attention=focus)


@torch.inference_mode()
def assess(model, frame, system, level, busy=False, join_only=False):
    start = time.perf_counter()
    # This evidence reader alone can only rest without cues. Free composition
    # is independent and never becomes an evidence item.
    available = tuple(
        item
        for item in frame.agenda
        if not (item.kind == "recollect" and (join_only or frame.recall))
        and not (item.kind == "episode" and (join_only or not frame.episode or frame.episode.complete))
        and not (item in frame.seen and item.kind in ("recollect", "episode"))
        and (
            item not in frame.seen
            or item.kind in ("focus", "forecast")
            or item.unresolved
            or item.conflict
        )
    )
    rows = [fields(item, frame, level, busy) for item in available]
    if not rows:
        rows = [[0, 0, 0, 0, 0, 0, 0.9, RUNS[level][0], float(busy), 0, 0]]
    i, utility, sync, expert = model.decide(rows)
    if i is not None and available and (not join_only or sync > 0.65):
        item = available[i]
        if item.kind == "episode":
            from .occasion_review import inspect as review_episode

            frame, (line, refs, extras, details) = review_episode(item, frame, system, level)
        elif item.kind == "recollect":
            frame, result = recall_one(item, frame, system, level)
            line, refs, extras, details = result
        else:
            line, refs, extras, details = inspect(item, frame, system)
        progress = dict(frame.progress)
        progress[item] = progress.get(item, 0) + 1
        frame = replace(
            frame,
            seen=(*frame.seen, item)[-24:],
            progress=tuple(progress.items())[-64:],
            agenda=tuple(dict.fromkeys((*frame.agenda, *extras)))[:16],
        )
        result = dict(
            kind=item.kind, title=NAMES[item.kind], summary=line, sources=list(refs), details=details
        )
    else:
        if join_only:
            return frame, None
        result = dict(kind="quiet", title=NAMES["quiet"], summary="", sources=[], details={})
    result.update(
        turn=frame.turn,
        elapsed_ms=round((time.perf_counter() - start) * 1000, 3),
        join=join_only,
        expert=expert,
        gain=round(utility, 4),
        sync=round(sync, 4),
    )
    return frame, result


@torch.inference_mode()
def reflect(model, frame, system, setting, tempo, composer, state, now, joining=False, *, flow=None):
    """Run the chosen computation off the socket thread. State is immutable
    until its owning stream checks the generation and accepts the result."""
    if tempo is None:
        updated, event = assess(model, frame, system, setting, joining, joining)
        return updated, event, None
    t0 = time.perf_counter()
    choice = choose(tempo, frame, state, now, setting, joining)
    action = choice.action
    if action in RUNS:
        updated, event = assess(model, frame, system, choice.level, joining, joining)
    elif joining:
        return frame, None, choice
    else:
        updated = frame
        event = dict(
            kind="quiet", title="休息", summary="", sources=[], turn=frame.turn, details={}, join=False
        )
        if action == "wander":
            from .resonance_review import review

            result = review(system, flow) if flow is not None else None
            if result:
                event.update(result)
            elif frame.turn == 0:
                # Only a page with no conversation may use cue-free imagery.
                # It is explicitly fictional and carries no observations.
                brief = composer.make(frame.mood, state.recent)
                event.update(kind="wander", title="自由联想", summary=brief, details=dict(fiction=True))
            else:
                # After a user turn, unrelated generated imagery must not be
                # presented as the current thought. Stay in attention instead.
                event.update(kind="quiet", title="维持关注", summary="", details=dict(grounded=False))
                action = "rest"
                choice = replace(choice, action="rest")
    if event is not None:
        if event["kind"] == "quiet" and not event.get("summary"):
            unresolved = sum(
                bool(getattr(item, "unresolved", False))
                for item in frame.agenda
                if not (
                    item.kind == "recollect" and frame.recall
                    or item.kind == "episode" and getattr(frame.episode, "complete", False)
                )
            )
            motive = getattr(flow, "choice", "stay") if flow is not None else "stay"
            turn = getattr(state, "quiet", 0)
            if motive != "stay":
                variants = (
                    "正在核对当前线索是否值得主动开口，尚未发出消息。",
                    "我在重新判断现在是否适合接话；还没有发送。",
                    "开口意愿正在变化，先继续观察当前线索，不急着发言。",
                    "把刚才的线索又过了一遍，暂未决定主动发言。",
                )
            elif frame.topic in FOCUS_NOTES:
                variants = FOCUS_NOTES[frame.topic]
            elif getattr(frame, "doing", "") or getattr(frame, "pending", None):
                variants = (
                    "仍有未完成事项占用专注，继续在后台核对；本次不发言。",
                    "先保留没做完的线索，继续检查，不打断当前节奏。",
                    "还有悬而未决的事项，我在后台接着想，暂不发言。",
                )
            elif unresolved:
                variants = (
                    f"保留 {unresolved} 条未完成线索，继续逐一核对；本次不发言。",
                    f"还有 {unresolved} 条线索没有核实完，先继续想，不急着说。",
                    f"正在回看尚未完成的 {unresolved} 条线索，当前保持安静。",
                )
            elif getattr(frame, "active_role", "none") != "none":
                variants = (
                    "角色场景仍在延续，继续留意上一句与可得线索；本次不发言。",
                    "还留在刚才的角色和情境里，先接着观察，不抢话。",
                    "角色语境保持连贯，继续核对上一幕留下的细节。",
                )
            else:
                variants = (
                    "持续关注当前话题，没有形成新的可核验线索；本次不发言。",
                    "仍在留意刚才的话题，暂时没有足够依据开口。",
                    "继续想了一会儿，没有找到新的可靠线索，先保持安静。",
                    "重新检查了现有线索，目前没有需要主动补说的内容。",
                )
            event["summary"] = variants[turn % len(variants)]
        event.update(
            effective="normal" if event["kind"] == "resonance" else action,
            depth=choice.level,
            next_seconds=round(choice.delay, 2),
            elapsed_ms=round((time.perf_counter() - t0) * 1000, 3),
        )
    return updated, event, choice


class Stream:
    """One small lane per connected page. The epoch guards both the input and the send boundary."""

    def __init__(self, model, system, send, inbox=None, *, tempo=None, composer=None):
        if (tempo is None) != (composer is None):
            raise ValueError("autonomous attention requires both models")
        self.tempo = tempo
        self.composer = composer
        self.impulse = getattr(system, "impulse", None)
        self.flow = None
        self.allow_speech = True
        now = time.monotonic()
        self.pulse = Pulse(now, now)
        self.latest = self.imagery = None
        self.inbox = inbox
        self.model = model
        self.system = system
        self.send = send
        self.level = "auto" if tempo is not None else "deep"
        self.epoch = 0
        self.count = 0
        self.checks = 0
        self.frame = None
        self.wake = asyncio.Event()
        self.ready = False
        self.last_kind = None

    def background_stats(self):
        """Report only counts from the anonymous, disconnected loop."""
        if self.allow_speech or self.inbox is not None or not self.frame or self.frame.turn:
            raise ValueError("private streams cannot publish background stats")
        return dict(checks=self.checks, images=self.count - self.errors, errors=self.errors)

    def clear_ideas(self):
        now = time.monotonic()
        self.pulse = Pulse(now, now)
        self.latest = self.imagery = None
        if self.impulse is not None:
            from .impulse_session import Flow

            self.flow = Flow.start(now)

    def record_public(self, epoch, event):
        """Only remember useful, actually delivered observations, not worker snapshots."""
        if not self.tempo or not self.ready or self.epoch != epoch or self.level == "off":
            return
        if not event or event["kind"] in ("error", "quiet", "focus", "forecast"):
            return
        if self.frame is None or self.frame.turn != event["turn"]:
            return
        fiction = event["kind"] == "wander"
        refs = () if fiction else tuple(event["sources"])
        self.latest = Published(
            event["turn"], self.frame.day, time.monotonic(), event["summary"], refs, fiction
        )
        if fiction:
            self.imagery = self.latest

    def visible_idea(self, turn, day, now=None):
        when = time.monotonic() if now is None else now
        return tuple(
            item if self.level != "off" and item and item.visible(turn, day.toordinal(), when) else None
            for item in (self.latest, self.imagery)
        )

    def interrupt(self):
        self.epoch += 1
        self.ready = False
        self.wake.set()

    def reset(self, c, day):
        self.interrupt()
        self.clear_ideas()
        self.count = self.checks = 0
        self.frame = freeze(c, day, {})
        self.ready = True
        self.last_kind = None
        self.wake.set()

    def set_level(self, level):
        # Thought is always resident. "off" is retained only as a legacy wire
        # value and is interpreted as the lightest continuing cadence.
        if level == "off":
            level = "low"
        self.interrupt()
        self.level = level
        self.ready = True
        self.wake.set()

    async def emit(self, epoch, event):
        if epoch != self.epoch or not self.ready:
            return
        self.checks += 1
        if event and event["kind"] != "quiet":
            self.count += 1
        if not event:
            return
        self.last_kind = event["kind"]
        packet = dict(type="awareness", level=self.level, number=self.count, checks=self.checks, **event)
        await self.send(packet, epoch)
        self.record_public(epoch, event)

    async def accept(self, c, day, out):
        """Update the live frame without forcing a thought tied to this reply.

        Input interrupts an in-flight read, changes the frame and wakes the
        independent thinking loop. The next emitted awareness event therefore
        belongs to its own cadence, never to the act of speaking.
        """
        self.interrupt()
        now = time.monotonic()
        if self.frame is None or self.frame.day != day.toordinal() or out.get("corrected"):
            self.clear_ideas()
        elif not out.get("tick") and c.turn != self.frame.turn:
            self.pulse = self.pulse.input(now)
        frame = freeze(c, day, out, self.frame)
        self.frame = frame
        if self.impulse is not None:
            from .impulse_session import observe

            self.flow = observe(self.impulse, self.flow, c, day.toordinal(), out, now)
            out["impulse"] = self.flow.public()
        self.ready = True
        self.wake.set()
        return None
    async def run(self):
        wait = 0.6
        while True:
            try:
                await asyncio.wait_for(self.wake.wait(), timeout=wait)
            except TimeoutError:
                pass
            else:
                self.wake.clear()
                wait = 0.45 if self.level in ("auto", "deep") else 0.95
                continue
            if not self.ready or self.level == "off" or self.frame is None:
                wait = 60
                continue
            epoch = self.epoch
            frame = self.frame
            _, active, idle = RUNS.get(self.level, RUNS["normal"])
            decision = None
            flow = None
            try:
                if self.impulse is not None:
                    from .impulse_session import hold, step

                    flow = await run_in_threadpool(
                        step,
                        self.impulse,
                        self.flow,
                        time.monotonic(),
                        busy=hold(frame),
                        enabled=self.allow_speech,
                    )
                updated, event, decision = await run_in_threadpool(
                    reflect,
                    self.model,
                    frame,
                    self.system,
                    self.level,
                    self.tempo,
                    self.composer,
                    self.pulse,
                    time.monotonic(),
                    flow=flow,
                )
            except (RuntimeError, ValueError, KeyError, IndexError, TypeError, AttributeError):
                # Pause the failed check. The user can still chat or reset the session.
                updated = frame
                event = dict(
                    kind="error",
                    title="回顾中断",
                    summary="当前线索核验失败，已保留原有会话。",
                    turn=frame.turn,
                    sources=[],
                    join=False,
                    elapsed_ms=0,
                    details={},
                )
            if epoch != self.epoch or not self.ready:
                continue
            self.frame = updated
            if flow is not None:
                if event["kind"] == "resonance":
                    from .resonance_review import accept_review

                    flow = accept_review(flow, event)
                self.flow = flow
                event["impulse"] = flow.public()
                if event.get("effective") == "rest":
                    event.update(effective="continuing", title="维持关注")
            await self.emit(epoch, event)
            if epoch != self.epoch or not self.ready:
                continue
            if decision:
                when = time.monotonic()
                sketch = event["summary"] if event["kind"] == "wander" else None
                self.pulse = self.pulse.advance(when, decision.action, event["kind"], sketch)
                if event["kind"] == "resonance":
                    self.pulse = replace(self.pulse, wandered=when)
            if (
                self.inbox is not None
                and self.ready
                and epoch == self.epoch
                and (
                    (not frame.recall and updated.recall)
                    or (
                        frame.episode
                        and not frame.episode.complete
                        and updated.episode
                        and updated.episode.complete
                    )
                )
                and not self.inbox.full()
            ):
                self.inbox.put_nowait(Proposal(epoch, updated))
            elif (
                flow
                and flow.choice != "stay"
                and self.allow_speech
                and event.get("kind") != "error"
                and self.inbox is not None
                and not self.inbox.full()
                and not hold(updated)
            ):
                from .impulse_session import Offer

                self.inbox.put_nowait(Offer(epoch, flow))
            if decision and (self.level == "auto" or decision.action in ("wander", "rest")):
                wait = decision.delay
            else:
                wait = idle if not event or event["kind"] in ("error", "quiet") else active
            if flow is not None:
                # Check cadence is independent from the decision to speak.
                level = (
                    flow.depth if self.level == "auto" else ("low", "normal", "deep").index(self.level)
                )
                wait = min(wait, (7.5, 4.0, 2.0)[level])
