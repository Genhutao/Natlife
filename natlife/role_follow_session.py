"""One role turn, one opportunity. Written on delivery, never by an idle proposal."""

from dataclasses import dataclass, replace
from secrets import randbits

from .role_follow import CAST, Observation, intensity, pick


@dataclass(frozen=True)
class Scene:
    day: int
    turn: int
    role: str
    actor: int
    at: float
    cue: str
    previous: str
    prior_turn: int
    witnesses: tuple
    affect: tuple
    ticket: int
    recent: tuple = ()
    echoes: tuple = ()


class Echo:
    """Act types such as 'other' collapse unrelated role lines together.

    Retain only bounded, process-local fingerprints of our own visible
    outputs. Compare actual wording, alongside the learned motive and
    recently delivered variants. No dialogue text goes into a profile.
    """

    @staticmethod
    def trace(text):
        letters = "".join(k for k in text[:384].casefold() if k.isalnum())
        if len(letters) < 2:
            return frozenset([hash(letters)]) if letters else frozenset()
        return frozenset(hash(letters[i : i + 2]) for i in range(len(letters) - 1))

    @classmethod
    def select(cls, options, history):
        for line in options:
            q = cls.trace(line)
            if q and all(2 * len(q & k) < 0.58 * (len(q) + len(k)) for k in history):
                return line
        return ""


def remember(before, out):
    if out.get("ended") and out.get("text") and not out.get("corrected"):
        return (*before, Echo.trace(out["text"]))[-4:]
    return before


def event(out, context):
    kind = out.get("style")
    op = out.get("operation") or {}
    intent = op.get("intent")
    if (
        not out.get("outgoing")
        or not out.get("ended")
        or out.get("corrected")
        or out.get("floor") not in ("pass", None)
        or out.get("intention") in ("listen", "silence", "pause", "bye")
    ):
        return "stop"
    if kind in CAST:
        return "entry"
    if kind == "word_use":
        if intent == "sharing":
            return "thanks" if op.get("move") == "give" else "meal"
        if intent == "appraisal":
            return "compliment" if op.get("move") in ("cute", "ability", "caring") else "correction"
        if intent == "gesture" and op.get("move") in ("act", "same", "reverse"):
            return {
                "toy": "play",
                "touch": "contact",
                "hug": "contact",
                "comfort": "company",
                "praise": "compliment",
            }.get(op.get("contact"), "none")
        if intent == "join":
            return "voice"
        return "none"
    if kind == "conversation" and intent == "relationship":
        relation = tuple(op.get("relation", ()))
        if relation[:2] in (("user", "agent"), ("agent", "user")) and relation[2:] == ("warm",):
            return "affection"
        return "none"
    if kind in ("verbatim", "role_goal", "conversation", "request", "purpose", "theatre", "quantity"):
        return "none"
    if kind in ("affection", "affinity", "mutual") or out.get("intention") == "affection":
        return "affection"
    if kind in ("company", "companion"):
        return "company"
    if kind == "imitation" and op.get("performed"):
        return "sound"
    if kind == "action_follow" and intent in ("meow", "bark"):
        return "sound"
    if context.mood in ("sad", "anxious", "lonely", "angry") and context.refs:
        return "sad"
    if context.mood in ("happy", "relieved") and context.refs:
        return "joy"
    if kind in ("surprise", "react", "attention"):
        return "attention"
    return "none"


def observe(flow, c, context, out, now):
    role = c.active_role
    if role not in CAST or out.get("corrected"):
        return None
    prev = flow.cast
    turn = c.turn
    actor = c._origin("actor")
    if not (
        prev
        and prev.day == context.day
        and prev.turn == turn - 1
        and prev.role == role
        and 0 <= now - prev.at < 145
        and prev.actor == actor
    ):
        prev = None
    cue = event(out, context)
    refs = tuple(k for k in out.get("sources", ()) if type(k) is int and 0 < k <= turn)
    echoes = prev.echoes if prev else ()
    recent = prev.recent if prev else ()
    if cue == "entry":
        prev = None
    past = prev.cue if prev and not flow.sends else "none"
    affect = (out.get("operation") or {}).get("affect_state", ())
    if len(affect) != 3:
        affect = prev.affect if prev else (0.0, 0.0, 0.0)
        affect = tuple(0.54 * x for x in affect)
    return Scene(
        context.day,
        turn,
        role,
        actor or 0,
        now,
        cue,
        past,
        prev.turn if prev else 0,
        refs,
        tuple(affect),
        randbits(64),
        recent,
        remember(echoes, out),
    )


def delivered(s, out):
    op = out.get("operation") or {}
    if (
        s
        and op.get("event") == "role_follow"
        and op.get("origin") == s.turn
        and out.get("ended")
        and not out.get("corrected")
        and out.get("voluntary")
        and out.get("text")
    ):
        return replace(
            s, recent=(*s.recent, (op["motive"], op["flavor"]))[-4:], echoes=remember(s.echoes, out)
        )
    return s


def plan(c, day, now):
    f = c.live_flow
    if not f or not f.cast:
        return
    s = f.cast
    if (
        s.day != day
        or s.turn != c.turn
        or f.context.turn != s.turn
        or s.role != c.active_role
        or not 0 <= now - s.at < 180
        or not s.actor
        or s.actor != (c._origin("actor") or 0)
    ):
        return
    # Current affect and residual body state both have an influence, without
    # creating a new user observation on each control tick.
    warmth, energy, hesitation = s.affect
    elapsed = now - s.at
    cues = f.context.signals
    permitted = bool(
        c.allow_speech
        and c.floor_action == "pass"
        and not c.suspended
        and not c.delayed
        and not c.simulation
        and not getattr(c.tape, "mode", None)
        and not c.subject
        and not c.occasion_ready
    )
    obs = Observation(
        s.role,
        s.cue,
        s.previous,
        min(1, max(cues[2] * 0.62, cues[1] * 0.65, 0.29 + warmth * 0.45)),
        min(1, max(cues[1], 0.32 + 0.46 * energy)),
        min(1, max(cues[0], hesitation, 0.0)),
        intensity(elapsed),
        elapsed / 190,
        max(0.0, min(1.0, f.state[-1])),
        min(1.0, len(s.recent) / 4),
        float(bool(f.sends)),
        float(permitted),
        1.0,
    )
    net = c.system.role_follow
    d = net.decide(obs)
    text, k = pick(net, obs, d, s.ticket, s.recent, Echo, s.echoes)
    src = [s.actor]
    if d.linked and s.prior_turn:
        src.append(s.prior_turn)
    src.extend((*s.witnesses, s.turn))
    refs = list(dict.fromkeys(src))
    op = dict(
        event="role_follow",
        origin=s.turn,
        motive=d.motive,
        flavor=k,
        confidence=round(d.confidence, 6),
        attention=s.cue,
        earlier=s.previous if d.linked else "none",
        willingness=round(d.readiness, 5),
        since=round(elapsed, 2),
        recent=len(s.recent),
    )
    return text, refs, op


def express(c, day, out, now):
    v = plan(c, day, now)
    if not v or not v[0]:
        out.update(
            text="", ended=True, style="quiet", channel="quiet", source=None, sources=[], linked=False
        )
        if v:
            out["role_review"] = v[2]
        return "think", ("normal" if v and v[2]["motive"] != "quiet" and v[2]["since"] < 24 else "rest")
    t, refs, op = v
    out.update(
        text=t,
        ended=True,
        style=c.active_role,
        channel="speak",
        track="actor",
        source=refs[0],
        sources=refs,
        linked=len(refs) > 1,
        operation=op,
    )
    return "act", "rest"


def describe(op, checks):
    if op["earlier"] != "none":
        checks.append("还参考了上一轮的互动。")
    checks.append("按当前互动和安静的时长决定是否开口，未把角色动作写成真实经历。")
    return dict(
        presence="沿用当前角色，和你打个招呼。",
        warmth="顺着刚才表达喜欢的话，回应你的亲近。",
        delight="这条延续刚才的开心或夸奖。",
        curl="顺着刚才的亲近动作，放松下来。",
        play="你刚才发起了玩耍，这条是接着玩。",
        listen="我想先在旁边陪你一会儿。",
        voice="沿用刚才的声音互动。",
        thanks="你刚才分了吃的给我，这条是回应你的好意。",
    )[op["motive"]]
