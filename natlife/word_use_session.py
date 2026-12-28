"""Resolve a predicted word-use frame against the current role or name weights.

A proposal has no side effects. Only the accepted operation commits a name,
and all name reads and erasures use the original decaying participant bank.
"""

from dataclasses import dataclass
import re
from datetime import date
from time import monotonic

import torch

from .dialogue_state import MAX_NAME
from .dialogue_voice import VARIANTS as CAST_VARIANTS
from .imitation_session import SCHEMA as SOUNDS
from .joint_session import available
from .role_goal_plan import VARIANTS
from .theatre_model import Interpretation
from .timeline import symbols

RELATE = re.compile(
    r"(?:这两句|前两句|刚才那两句|两句话).{0,10}(?:关系|相关|关联|对照|比较|一样|不同)"
    r"|(?:比较|对照|联系|串联).{0,10}(?:这两句|前两句|两句话)"
    r"|(?:是不是|是否).{0,8}(?:同一件事|一个意思|相关)"
)


@dataclass(frozen=True)
class Proposal:
    text: str
    sources: tuple
    details: dict
    binding: object = None
    witness: object = None

    def report(self):
        return self.details


def meaning(out):
    """Compact accepted acts only. Never recover a topic by reading reply text."""
    s = out.get("style")
    op = out.get("operation") or {}
    intent = op.get("intent")
    if s == "word_use":
        if intent == "inquiry" and op.get("angle") == "said_host" and not op.get("voluntary_source"):
            return "last_answer"
        return {
            "my_name": "assigned",
            "ask_my_name": "label",
            "say_label": "label",
            "reject_label": "dispute",
            "deny_label": "dispute",
            "erase_my_name": "dispute",
            "recite": "repeat",
            "origin": "origin",
            "peer_origin": "peer_origin",
            "curious": "reason",
        }.get(intent, "")
    if s in ("about", "identity") and out.get("intention") == "identity":
        return "name"
    if s == "theatre":
        return {"my_name": "assigned", "ask_my_name": "label", "erase_my_name": "dispute"}.get(
            out.get("scene"), ""
        )
    if s == "verbatim":
        return "repeat"
    if s == "imitation" and op.get("performed"):
        return "imitate"
    if s == "action_follow" and intent in ("meow", "bark"):
        return "imitate"
    if s == "conversation" and op.get("anchor") == "peer":
        return "label"
    if s == "request" and op.get("recognized"):
        return "answer" if op.get("executed") else "question" if op.get("expression") else "constraint"
    if s == "occasion":
        return "event" if op.get("event") in ("record", "append", "amend") else "recall"
    if s in ("companion", "company"):
        return "support"
    if s in ("affective", "angry", "happy", "relieved", "sad", "anxious", "lonely"):
        return "feeling"
    if s in ("cat", "named", "villain", "knight"):
        return "role"
    if s == "role_exit":
        return "leave"
    return ""


def recent_pair(c, day, now):
    rows = available(c.live_flow, day, c.turn, c.active_role, now)
    if len(rows) < 2 or getattr(c.live_flow, "sends", 0):
        return ()
    a, b = rows[-2:]
    if (a.turn, b.turn) != (c.turn - 1, c.turn) or a.revoked or b.revoked:
        return ()
    if not a.meaning or not b.meaning:
        return ()
    return a, b


def semantic(c, day, variant, at, read, info, text=None):
    """Compare only contiguous, current, same-role frames. Never invent a link."""
    from .joint_session import name
    from .timeline import decode

    action = read.action
    current = c.turn + 1
    rows = available(c.live_flow, day, c.turn, c.active_role, at)
    latest = rows[-1] if rows and rows[-1].turn == c.turn else None
    voice = c.system.word_voice

    def say(k):
        return voice.say(k, variant)

    def send(line, refs=(), change=None, **data):
        if line:
            return Proposal(line, tuple(dict.fromkeys([*refs, current])), dict(info, **data), change)

    if action == "relate":
        if text is not None and not RELATE.search(text):
            return
        pair = recent_pair(c, day, at)
        if not pair:
            return send(say("need_pair"), compared=False)
        a, b = pair
        key, p = c.system.word_use.link.predict(a.meaning, b.meaning)
        line = say(key)
        if not line or line.count("X") != 1 or line.count("Y") != (key != "same"):
            return
        x, y = say("about_" + a.meaning), say("about_" + b.meaning)
        if not x or not y:
            return
        return send(
            line.replace("X", x).replace("Y", y),
            (a.turn, b.turn),
            compared=True,
            relation_type=key,
            topics=[a.meaning, b.meaning],
            link_confidence=round(p, 5),
        )
    if action == "origin":
        if c.active_role != "none":
            actor = c._origin("actor")
            return send(say("role_origin"), (actor,) if actor else (), speaker="role")
        related = latest and latest.meaning in ("name", "origin")
        return send(
            say("origin_again" if related and latest.meaning == "origin" else "origin"),
            (latest.turn,) if related else (),
            speaker="self",
        )
    if action == "curious":
        refs = (
            (latest.turn,)
            if latest and latest.meaning in ("repeat", "imitate", "question", "role", "answer")
            else ()
        )
        return send(say("curious"), refs)
    if action == "not_address":
        return send(say(action))
    if action not in ("say_label", "deny_label", "reject_label", "peer_origin"):
        return
    entity, src = name(c, day)
    word = decode([int(t) for t in entity.flatten() if t]) if src else ""
    if action == "say_label":
        return send(word, (src,), bound=True) if word else send(say("say_unknown"), bound=False)
    if action == "peer_origin":
        return (
            send(say("peer_origin"), (src,), bound=True)
            if word
            else send(say("peer_absent"), bound=False)
        )
    # Clear only the disputed value. A correction of another name is not
    # evidence against an existing address. No new label is written here.
    if not word or read.word != word:
        return send(say(action), removed=False)
    cue = Interpretation("erase_my_name", torch.zeros(1, MAX_NAME, dtype=torch.long), read.confidence)
    update = c.system.theatre.memory.binding.propose(
        cue, c.active_role, c.cast_weights, date.fromordinal(day), current
    )
    if update.route == "forget_peer":
        return send(say("removed"), (src,), update, removed=True)


def voice_origin(c, day, now):
    rows = available(c.live_flow, day, c.turn, c.active_role, now)
    if rows and rows[-1].turn == c.turn and not getattr(c.live_flow, "sends", 0):
        last = rows[-1]
        anchor = last.turn
        if last.axis:
            prev = next((r for r in reversed(rows[:-1]) if r.sound and r.turn in last.witnesses), None)
            if prev is not None:
                last = prev
        if last.sound in SOUNDS[1]:
            root = next((r for r in rows if r.turn == last.origin and r.sound == last.sound), None)
            if root and 0 < c.turn + 1 - root.turn <= 4 and 0 <= now - root.created < 150:
                return last.sound, tuple(dict.fromkeys([root.turn, last.turn, anchor])), root.turn
    if c.active_role == "cat":
        source = c._origin("actor")
        if source:
            return "meow", (source,), None
    return "", (), None


def propose(c, text, day, variant, now=None):
    if c.delayed or c.simulation is not None:
        return
    at = monotonic() if now is None else now
    if (getattr(c.system, "appraisal", None) and not c.suspended
            and c.floor_action in ("pass", "single")):
        from .reception_appraisal_session import propose as assess

        evaluation = assess(c, text, day, variant, at)
        if evaluation:
            return evaluation
    if getattr(c.system, "reception", None) and c.floor_action in ("pass", "single", "quiet", "listen"):
        from .reception_session import propose as receive

        holding = c.floor_action == "quiet"
        if holding or not c.suspended:
            reply = receive(c, text, day, variant, at, holding=holding)
            if reply:
                return reply
    if c.suspended or c.floor_action not in ("pass", "single"):
        return
    if getattr(c.system, "sharing", None) is not None:
        from .referent_share_session import propose as share

        response = share(c, text, day, variant, at)
        if response:
            return response
    if getattr(c.system, "adjustment", None) is not None:
        from .word_adjustment_session import propose as feedback

        suggestion = feedback(c, text, day, variant, at)
        if suggestion:
            return suggestion
    sound, source, root = voice_origin(c, day, at)
    if getattr(c.system, "exchange", None) is not None:
        from .word_exchange_session import enact

        proposal = enact(c, text, day, variant, at, (sound, source, root))
        if proposal:
            return proposal
    if getattr(c.system, "episode", None) is not None:
        from .word_episode_session import perform

        episode = perform(c, text, day, variant, at, (sound, source, root))
        if episode:
            return episode
    read = c.system.word_use.read(text, bool(sound))
    if read is None:
        return
    turn = c.turn + 1
    action = read.action
    info = dict(event="word_use", intent=action, confidence=round(read.confidence, 6))
    if action in ("my_name", "ask_my_name", "erase_my_name"):
        theatre = c.system.theatre
        if not theatre or not theatre.memory:
            return
        tokens = list(symbols(read.word)) if read.word else []
        if len(tokens) > MAX_NAME or bool(tokens) != (action == "my_name"):
            return
        entity = torch.zeros(1, MAX_NAME, dtype=torch.long)
        if tokens:
            entity[0, : len(tokens)] = torch.tensor(tokens)
        view = Interpretation(action, entity, read.confidence)
        binding = theatre.memory.binding.propose(
            view, c.active_role, c.cast_weights, date.fromordinal(day), turn
        )
        if binding.route not in ("hello_peer", "ask_my_name", "forget_peer", "unknown_peer", "unknown"):
            return
        line, ended = theatre.memory.speak(binding, c.active_role, variant % CAST_VARIANTS)
        if not line or not ended:
            return
        actor = c._origin("actor") if c.active_role != "none" else None
        refs = tuple(dict.fromkeys(i for i in (binding.source, actor, turn) if i))
        info.update(bound=bool(binding.source), route=binding.route)
        return Proposal(line, refs, info, binding)
    if action == "recite" and read.word:
        return Proposal(read.word, (turn,), dict(**info, length=len(read.word)))
    var = VARIANTS[variant % len(VARIANTS)]
    if action == "call" and sound:
        line = c.system.imitation_voice.spell((read.count, sound, var))
        refs = tuple(dict.fromkeys([*source, turn]))
        if line:
            return Proposal(
                line,
                refs,
                dict(
                    event="imitation",
                    intent=read.count,
                    sound=sound,
                    origin=root or turn,
                    linked=bool(root),
                    performed=True,
                    contextual=True,
                    confidence=info["confidence"],
                ),
            )
    if action in ("ask_sound", "new_problem"):
        line = c.system.word_voice.spell((action, var))
        if line:
            return Proposal(line, (turn,), info)
    return semantic(c, day, variant, at, read, info, text)


def describe(op, checks):
    if op["intent"] in ("affect_follow", "stage_view"):
        return op.get("explanation", "")
    if op["intent"] == "recall_basis":
        from .occasion_dialogue import NAMES

        labels = "、".join(NAMES.get(k, "消息来源") for k in op["fields"])
        return f"回查了上一条回答所用的{labels}和原始来源。"
    if op["intent"] == "scene_reference":
        return op.get("explanation", "")
    if op["intent"] == "link":
        from .turn_link_session import describe as link

        return link(op, checks)
    if op["intent"] == "inquiry":
        from .word_inquiry_session import describe as question

        return question(op, checks)
    if op["intent"] == "appraisal":
        from .reception_appraisal_session import describe as evaluation

        return evaluation(op, checks)
    if op["intent"] == "sharing":
        from .referent_share_session import describe as explain

        return explain(op, checks)
    if op["intent"] == "support":
        from .reception_binding import describe as support

        return support(op, checks)
    if op["intent"] == "receipt":
        from .reception_session import describe as receive

        return receive(op, checks)
    if op["intent"] == "adjustment":
        from .word_adjustment_session import describe as feedback

        return feedback(op, checks)
    if op["intent"] == "gesture":
        from .word_gesture_session import describe as summarize

        return summarize(op, checks)
    if op["intent"] in ("join", "repair"):
        from .word_exchange_session import describe as report

        return report(op, checks)
    if op["intent"] == "episode":
        from .word_episode_session import describe as account

        return account(op, checks)
    if op["intent"] in ("deny_label", "reject_label"):
        return (
            "这次否定了原来的称呼，已撤销。"
            if op["removed"]
            else "你否定了这个称呼，它没有被记成你的名字。"
        )
    if op["intent"] == "origin":
        return "你在问名字的来历。我没有找到能说明取名缘由的依据。"
    if op["intent"] == "relate":
        if not op["compared"]:
            return "暂时没有两条能连续核对的线索。"
        checks.append("只比较前两句话的主题和用意，无法据此断言具体细节都相同。")
        return "对照了你连续两句话的主题和用意。"
    if op["intent"] == "curious":
        return "你想谈谈自己提出这个请求的原因。"
    if op["intent"] == "not_address":
        return "你在说做一件事有难度。"
    if op["intent"] == "peer_origin":
        return "你在问我依据什么来称呼你。"
    if op["intent"] == "say_label":
        return "你希望我直接喊出你的名字。"
    if op["intent"] == "my_name":
        return "你在告诉我该怎么称呼你。"
    if op["intent"] == "ask_my_name":
        return "从先前的称呼记录中核对了你说的名字。" if op["bound"] else "还没找到有依据的称呼。"
    if op["intent"] == "erase_my_name":
        return "已更新当前对话里的称呼记录。"
    if op["intent"] == "recite":
        checks.append("引述的内容没有写入称呼记录。")
        return "你让我照着念出一段文字。"
    if op["intent"] == "ask_sound":
        return "还没有足够线索确定你想听哪种叫声。"
    return "你想换一道题，我先确认题型。"
