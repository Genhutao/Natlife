"""Use compact concepts to resolve questions about this conversation.

Only the accepted utterance updates the trace. Role and date changes,
expiry and edits invalidate the relevant evidence. There is no history
prompt. The only literal value exposed to the decoder is a name read
through the existing, decaying speaker binding weights.
"""

from dataclasses import dataclass
from datetime import date

import torch

from .dialogue_state import MAX_NAME
from .joint_turn import CHOICES, OUTCOMES, PEER, PERSONAL
from .occasion_dialogue import Recall

# The available channel is text only. A capability must have a known
# outcome before it can support a later bare yes/no or explanation.
ABILITIES = {
    "speak": ("yes", "why_speak"),
    "read": ("yes", "why_read"),
    "hear": ("no", "why_sense"),
    "vision": ("no", "why_sense"),
    "talk_mode": ("no", "why_sense"),
    "teach": ("yes_learn", "why_learn"),
    "learn": ("yes", "why_learn"),
    "typo": ("yes", "why_typo"),
    "join": ("yes_learn", "why_join"),
    "lasting": ("no", "why_memory"),
    "aware": ("unsure", "why_aware"),
    "tender": ("unsure", "why_feel"),
    "obliged": ("optional", "why_choice"),
    "discretion": ("yes", "why_choice"),
    "physical": ("no", "why_physical"),
}
DOMAINS = {
    "speak": "talk",
    "read": "read",
    "typo": "read",
    "hear": "senses",
    "vision": "senses",
    "talk_mode": "senses",
    "teach": "learning",
    "learn": "learning",
    "join": "companion",
    "interest": "names",
    "peer": "names",
    "lasting": "memory",
    "aware": "persona",
    "tender": "persona",
    "love_concept": "affection",
    "relationship": "affection",
    "obliged": "persona",
    "discretion": "persona",
    "physical": "senses",
    "prior_request": "request",
    "prior_done": "request",
    "inverse_request": "request",
    "initial_request": "request",
    "initial_done": "request",
    "request_owner": "request",
    "prior_formula": "request",
}


@dataclass(frozen=True)
class Notion:
    turn: int
    created: float
    role: str
    topic: str
    capability: str = ""
    origin: int = 0
    mood: str = "neutral"
    strength: float = 0.0
    amended: bool = False
    witnesses: tuple = ()
    relation: tuple = ()
    revoked: bool = False
    moment: str = ""
    sound: str = ""
    meaning: str = ""
    vocal_count: str = ""
    axis: str = ""
    prototype: str = ""
    vocal_query: bool = False
    gesture: object = None
    interaction: object = None
    regulation: object = None
    portion: object = None
    appraisal: str = ""


def available(flow, day, turn, role, now):
    if not flow or flow.context.day != day or flow.context.turn != turn:
        return ()
    return tuple(
        row
        for row in flow.notions
        if row.role == role and 0 <= turn - row.turn < 14 and 0 <= now - row.created < 720
    )


def concept(out, ctx):
    """Project only accepted semantic events, never decoder substrings."""
    style = out.get("style")
    intent = out.get("intention")
    op = out.get("operation") or {}
    if style == "social_subject" and (out.get("speaker_view") or {}).get("expression") == "preference":
        return "meal"
    if style == "word_use":
        if op.get("intent") == "sharing":
            return "meal"
        if op.get("intent") in ("my_name", "ask_my_name", "erase_my_name", "say_label", "deny_label", "reject_label", "peer_origin"):
            return "names"
        return "talk"
    if style == "imitation" or (style == "action_follow" and op.get("intent") in ("meow", "bark")):
        return "talk"
    if style == "conversation":
        if op.get("intent") == "moment":
            return op["topics"][0]
        return DOMAINS.get(op["anchor"], "")
    if style == "request" and op["recognized"]:
        return "request"
    if style == "quantity":
        return "request"
    if style == "verbatim":
        return "copy"
    if style == "purpose":
        return "reason"
    if (
        style == "action_follow"
        and op.get("kind") in ("math", "copy", "note")
        and op.get("intent") not in ("again", "self", "meow", "play", "laugh", "bark")
    ):
        return "reason"
    if style == "occasion":
        if op["event"] in ("record", "append", "amend"):
            return "meal" if ctx.topic and ctx.topic.field == "food" else "memory"
        return "memory"
    if style == "theatre" and out.get("scene") in ("my_name", "ask_my_name", "erase_my_name"):
        return "names"
    if style in ("affection", "affinity", "affinity_why", "mutual") or intent == "affection":
        return "affection"
    if (
        style in ("affective", "lonely", "sad", "angry", "anxious", "happy", "relieved")
        or ctx.mood != "neutral"
    ):
        return "feelings"
    if (
        style in ("role_exit", "knight", "named", "cat", "villain", "role_talk")
        or out.get("role") != "none"
        and style == "theatre"
    ):
        return "roles"
    if style in ("companion", "company") or intent == "companion":
        return "companion"
    if style in ("greet", "about", "identity"):
        return "talk" if style == "greet" else "persona"
    if style in ("food", "appetite", "meal"):
        return "meal"
    if style in ("situation", "practical", "outcome"):
        return "plan"
    if style in ("spark", "stories", "story"):
        return "story"
    if style in ("objection", "deny", "correct"):
        return "correction"
    if style in ("reverie", "contact"):
        return "presence"
    return ""


def remember(flow, day, c, out, ctx, now):
    if out.get("corrected"):
        return ()
    prev = available(flow, day, c.turn - 1, c.active_role, now)
    topic = concept(out, ctx)
    if not topic:
        return prev
    op = out.get("operation") or {}
    cap = op.get("anchor", "")
    if cap not in ABILITIES:
        cap = ""
    refs = tuple(
        dict.fromkeys(
            (*(x for x in out.get("sources", ()) if type(x) is int and 0 < x <= c.turn), c.turn)
        )
    )
    changed = bool(op.get("revised") or op.get("update") in ("replace", "withdraw", "refute", "confirm"))
    direct = bool(
        op.get("recognized")
        or op.get("bound")
        or out.get("scene") == "my_name"
        or ctx.topic
        or op.get("why") not in (None, "none")
    )
    strength = 1.0 if direct else (0.0 if topic in ("talk", "companion") else 0.5)
    from .word_use_session import meaning

    imitated=out.get("style")=="imitation" and op.get("performed")
    other_sound={"meow":"meow","bark":"bark"}.get(op.get("intent"),"") if out.get("style")=="action_follow" else ""
    axis = ""
    if op.get("intent") == "episode" and op.get("supported"):
        if op["field"] in ("heard", "same_sound"):
            axis = "sound"
        if op["field"] in ("how_many", "same_count"):
            axis = "count"
    gesture = interaction = None
    quoted = ""
    if getattr(getattr(c, "system", None), "exchange", None) is not None:
        from .word_acting import Trace
        from .word_exchange_session import prototype

        quoted = prototype(c, out)
        if getattr(c.system, "gesture", None) and out.get("style") == "word_use":
            from .word_gesture_session import observed

            interaction = observed(op)
            if interaction and op.get("affect_state"):
                gesture = Trace(op["motion"], tuple(op["affect_state"]))
        if out.get("style") == "word_use" and op.get("intent") in ("join", "repair"):
            gesture = Trace(op["motion"], tuple(op["affect_state"]))
    regulation = None
    if getattr(getattr(c, "system", None), "adjustment", None):
        from .word_adjustment_session import observed

        regulation = observed(op, c.turn)
    portion = None
    if getattr(getattr(c, "system", None), "sharing", None):
        from .word_sharing_session import offered

        portion = offered(c, out, now)
    assessment = ""
    if op.get("intent") == "appraisal" and out.get("outgoing") and out.get("ended"):
        if op.get("move") in ("cute", "ability", "caring", "jab", "withdraw"):
            assessment = op["move"]
        elif op.get("move") == "recall":
            assessment = "read"
        if op.get("affect_state"):
            from .word_acting import Trace

            gesture = Trace(op["motion"], tuple(op["affect_state"]))
    item = Notion(
        c.turn,
        now,
        c.active_role,
        topic,
        cap,
        c.turn if other_sound else op.get("origin", 0),
        ctx.mood,
        strength,
        changed,
        refs,
        tuple(op.get("relationship_focus", op["relation"]))
        if op.get("intent") == "relationship"
        else (),
        op.get("revoked", False) if op.get("intent") == "relationship" else False,
        op["field"] if op.get("intent") == "moment" else "",
        op["sound"] if imitated else other_sound,
        meaning(out),
        op["intent"] if imitated and op.get("intent") in ("once", "twice", "thrice") else "",
        axis,
        quoted,
        op.get("intent") == "episode" and op.get("field") in ("heard", "how_many", "same_count", "same_sound"),
        gesture,
        interaction,
        regulation,
        portion,
        assessment,
    )
    return (*prev, item)[-14:]


def name(c, day):
    cast = getattr(c.system, "theatre", None)
    prior = getattr(c, "cast_weights", None)
    if not cast or not cast.memory or prior is None:
        return None, None
    from .theatre_model import Interpretation

    cue = Interpretation("ask_my_name", torch.zeros(1, MAX_NAME, dtype=torch.long), 1.0)
    memory = cast.memory.binding.propose(cue, c.active_role, prior, date.fromordinal(day), c.turn + 1)
    if memory.route != "ask_my_name" or not memory.source:
        return None, None
    return memory.entity, memory.source


def detail(c, row, label, day):
    """Restore a noun only through the selected cue's still-valid witness."""
    if row.topic == "names":
        value, source = name(c, day)
        if value is not None and source in row.witnesses:
            from .timeline import decode

            subject = decode([i for i in value.flatten().tolist() if i])
            return label + "「" + subject + "」", (source,)
    if row.topic in ("request", "copy"):
        from time import monotonic

        from .action_follow import recent
        from .timeline import decode

        kind = "math" if row.topic == "request" else "copy"
        a = next(
            (
                a
                for a in reversed(recent(c.live_flow, day, c.turn, monotonic()))
                if a.kind == kind and a.role == c.active_role and a.turn in row.witnesses
            ),
            None,
        )
        if a and a.operand:
            return label + "「" + decode(a.operand) + "」", (a.turn,)
    if row.topic == "meal" and c.diary:
        bank = c.system.occasions
        for entry in reversed(c.diary.rows):
            food = entry.get("food")
            if not food or not (set(food.witnesses) & set(row.witnesses)):
                continue
            if bank.retained((entry,), day, c.turn)[0] < 0.16:
                continue
            return label + "「" + bank.decode(food) + "」", food.witnesses
    return label, ()


def brief(c, day, rows, voice, variant):
    chosen = c.system.gist.select(rows, c.turn)
    if not chosen:
        return voice.say("unknown", variant), (), ()
    names = []
    refs = []
    for row in chosen:
        label = voice.say("topic_" + row.topic, variant)
        label, witnesses = detail(c, row, label, day)
        names.append(label)
        refs.extend((*witnesses, row.turn))
    intro = voice.say("summary", variant)
    part = voice.say("newer", variant)
    words = "、".join(names[:-1]) + part + names[-1] if len(names) > 1 else names[0]
    return intro + words + "。", tuple(dict.fromkeys(refs)), tuple(a.topic for a in chosen)


def communicate(c, sense, day, variant, now):
    act = sense.act
    if act in OUTCOMES and sense.valid and sense.score >= 0.965:
        from .choice_record import speech_record

        report = speech_record(c, act, day, variant, now)
        if report:
            report.report()["confidence"] = round(sense.score, 6)
        return report
    if not sense.valid or act not in (*PERSONAL, *CHOICES, *PEER, "summary", "binary", "justify"):
        return
    if sense.score < 0.965:
        return
    rows = available(c.live_flow, day, c.turn, c.active_role, now)
    role = c.active_role
    voice = c.system.joint_voice
    presentation = None
    angle = anchor = act
    refs = []
    origin = c.turn + 1
    topics = ()
    entity = None
    if act == "summary":
        line, refs, topics = brief(c, day, rows, voice, variant)
    else:
        if act in ("binary", "justify"):
            if not rows or rows[-1].turn != c.turn or not rows[-1].capability:
                return
            last = rows[-1]
            anchor = last.capability
            angle = ABILITIES[anchor][int(act == "justify")]
            origin = last.origin
            refs.extend([origin, last.turn])
        if act in PEER:
            entity, source = name(c, day)
            if source:
                refs.append(source)
                angle += "_known"
        if act == "join":
            feeling = next(
                (t for t in reversed(rows) if t.topic == "feelings" and c.turn - t.turn <= 2), None
            )
            if feeling:
                if feeling.mood in ("sad", "anxious", "angry"):
                    angle = "sensitive"
                elif feeling.mood == "lonely":
                    angle = "shared"
                elif feeling.mood in ("happy", "relieved"):
                    angle = "positive"
                if angle != "join":
                    refs.append(feeling.turn)
        if role != "none":
            actor = c._origin("actor")
            if actor:
                refs.append(actor)
        option = getattr(c, "delivery_option", None)
        if option and entity is None and act not in ("binary", "justify"):
            from .dialogue_voice import VARIANTS
            from .word_adjustment_session import realize

            candidates = [voice.say(angle, i, role, entity) for i in range(VARIANTS)]
            (line, _), presentation = realize(
                [(s, bool(s)) for s in candidates], option, variant % VARIANTS
            )
        else:
            line = voice.say(angle, variant, role, entity)
        if entity is not None:
            from .timeline import decode

            rendered = decode([i for i in entity.flatten().tolist() if i])
            if not rendered or rendered not in line:
                return
    if not line:
        return
    discussed = 0
    if anchor in ("obliged", "discretion"):
        from .action_follow import recent

        # A question about choosing need not name the object again. Link
        # only the most recent, still-present proposal under discussion.
        trail = recent(c.live_flow, day, c.turn, now)
        item = next((a for a in reversed(trail) if a.kind != "initiative"), None)
        if (
            item
            and item.role == role
            and item.kind in ("math", "copy")
            and max(item.updated, item.turn, item.completed) == c.turn
        ):
            discussed = item.turn
            refs.extend([item.turn, c.turn])
    op = dict(
        event="conversation",
        intent=act,
        angle=angle,
        anchor=anchor,
        origin=origin,
        discussed=discussed,
        topics=topics,
        confidence=round(sense.score, 6),
        bound=bool(entity is not None),
        invited=act in ("join", "teach", "interest", "binary"),
    )
    if presentation:
        op["presentation"] = presentation
    return Recall(line, tuple(dict.fromkeys((*refs, c.turn + 1))), op)
