"""Convert observations to a proposal. Quoting and acting have separate lifetimes."""

from dataclasses import dataclass

from .joint_session import available
from .role_goal_plan import VARIANTS
from .word_episode import Query
from .word_use_session import Proposal


@dataclass(frozen=True)
class Evidence:
    quote: object = None
    action: object = None
    root: object = None

    @property
    def kind(self):
        if self.quote and self.action:
            return "quote_new" if self.quote.turn > self.action.turn else "action_new"
        if self.quote:
            return "quote"
        return "action" if self.action else "empty"


def examples(rows, turn, now, sends):
    if sends:
        return Evidence()
    quote = action = root = None
    for i, r in enumerate(reversed(rows), 1):
        if r.turn != turn - i or i > 4 or not 0 <= now - r.created < 150 or r.revoked:
            break
        if r.prototype:
            if quote is None:
                quote = r
        elif r.sound:
            if action is None:
                root = next(
                    (x for x in rows if x.turn == r.origin and x.sound == r.sound and not x.revoked),
                    None,
                )
                if not root or not 0 < turn - root.turn <= 4 or not 0 <= now - root.created < 150:
                    break
                action = r
        elif not (r.vocal_query or r.axis):
            # A name, a topic change, a stop request and a different quotation
            # cannot revive a prior demonstration.
            break
    return Evidence(quote, action, root)


def prototype(c, out):
    reader = getattr(c.system, "exchange", None)
    if not reader or out.get("corrected") or not out.get("outgoing") or not out.get("ended"):
        return ""
    s = out.get("style")
    op = out.get("operation") or {}
    if s != "verbatim" and not (s == "word_use" and op.get("intent") == "recite"):
        return ""
    move = reader.read(out.get("text", ""), quoted=True)
    return move.source if move and move.action == "example" else ""


def enact(c, text, day, variant, now, voice):
    from .imitation_session import SCHEMA as CALL
    from .word_acting import CONTACT
    from .word_episode_session import perform

    reader = c.system.exchange
    flow = c.live_flow
    turn = c.turn + 1
    rows = available(flow, day, c.turn, c.active_role, now)
    if getattr(c.system, "gesture", None):
        from .word_gesture_session import propose

        scene = propose(c, text, rows, variant, now)
        if scene:
            return scene
    cue = examples(rows, turn, now, getattr(flow, "sends", 0))
    cat = c.active_role == "cat"
    m = reader.read(text, cat, cue.kind)
    if not m:
        return
    conf = round(m.confidence, 6)
    actor = c._origin("actor") if c.active_role != "none" else None
    if m.action in ("join", "repair"):
        feeling = "repair" if m.action == "repair" else m.feeling
        if feeling not in CONTACT or (not cat and m.action == "join"):
            return
        g, line, used = c.system.acting.perform(feeling, cat, rows, now, turn, variant)
        if not line:
            return
        refs = tuple(dict.fromkeys(i for i in (actor, *used, turn) if i))
        return Proposal(
            line,
            refs,
            dict(
                event="word_use",
                intent=m.action,
                motion=g.motion,
                affect_state=list(g.state),
                cue=feeling,
                history=list(used),
                confidence=conf,
                performed=False,
            ),
        )
    if m.action in ("heard", "how_many"):
        # An explicit singular question chooses the property itself. It
        # doesn't inherit a comparison from a prior unrelated exchange.
        return perform(
            c, text, day, variant, now, voice, request=Query(m.action, "latest", "none", m.confidence)
        )
    v = VARIANTS[variant % len(VARIANTS)]
    if m.action == "ask":
        line = c.system.word_voice.spell(("ask_sound", v))
        if line:
            return Proposal(line, (turn,), dict(event="word_use", intent="ask_sound", confidence=conf))
        return
    if m.action != "imitate" or m.number not in ("once", "twice", "thrice"):
        return
    quote = None
    origin = turn
    if m.source == "quote" and cue.quote:
        sound = cue.quote.prototype
        quote = cue.quote.turn
        prior = (quote,)
    elif m.source == "action" and cue.action:
        sound = cue.action.sound
        origin = cue.root.turn
        prior = (origin, cue.action.turn)
        if rows[-1].axis and cue.action.turn in rows[-1].witnesses:
            prior = (*prior, rows[-1].turn)
    elif m.source == "actor" and cat and actor:
        sound = "meow"
        prior = (actor,)
    else:
        return
    if sound not in CALL[1]:
        return
    line = c.system.imitation_voice.spell((m.number, sound, v))
    if line:
        return Proposal(
            line,
            tuple(dict.fromkeys((*prior, turn))),
            dict(
                event="imitation",
                intent=m.number,
                sound=sound,
                origin=origin,
                linked=origin != turn,
                example_turn=quote,
                referent=m.source,
                performed=True,
                contextual=True,
                confidence=conf,
            ),
        )


def describe(op, checks):
    if op.get("history"):
        checks.append("结合了刚才的动作和反馈。")
    if op["intent"] == "repair":
        return "你希望我别重复同一种回应。"
    if op.get("cue") == "gentle":
        return "这次互动偏温和，小猫的动作也放轻了。"
    if op.get("cue") == "lively":
        return "这次想和小猫一起玩。"
    return "你在用猫叫跟小猫打招呼。"
