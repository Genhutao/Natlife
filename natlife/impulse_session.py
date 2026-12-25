"""Keep thinking, asking for the floor, and delivering a message independent.

Only grounded numerical state and source numbers survive input. Time, a
user-permitted floor and successful sends are observations, not commands to
speak. The socket's single writer alone can accept a proposal.
"""

from dataclasses import dataclass, replace
from math import exp

from .affective_memory import CORE, FEELINGS
from .concern_context import Thread
from .impulse import CHANNELS, MOTIVES

LABELS = ("挂念", "喜悦", "陪伴", "好奇", "联想")
ZERO = (0.0,) * len(CHANNELS)


@dataclass(frozen=True)
class Context:
    turn: int = 0
    day: int = 0
    signals: tuple = (0.0, 0.0, 0.0, 0.0, 0.28)
    refs: tuple = ()
    mood: str = "neutral"
    hold: bool = False
    topic: object = None
    row: object = None
    adjacent: tuple = ()
    role: str = "none"
    delivery: str = "empty"


@dataclass(frozen=True)
class Flow:
    context: Context
    state: tuple
    last: float
    heard: float
    said: float
    sends: int = 0
    checks: int = 0
    choice: str = "stay"
    depth: int = 0
    certainty: float = 0.0
    spoken: tuple = ()
    prior: tuple = ZERO
    reviewed: tuple = ()
    plan: tuple = ()
    connection: Thread = Thread()
    overlap: float = 0.0
    actions: tuple = ()
    notions: tuple = ()
    support: tuple = ()
    cast: object = None
    # Single volatile L1 slot for a delivered follow-up. Never passed to a prompt or profile.
    last_send: tuple = ()
    send_refs: tuple = ()
    links: tuple = ()
    delivered_tone: str = "none"

    @classmethod
    def start(cls, now):
        return cls(Context(), ZERO, now, now, now)

    def public(self):
        k = max(range(len(MOTIVES)), key=lambda i: self.state[i])
        return dict(
            checks=self.checks,
            elapsed=round(max(0.0, self.last - self.heard), 1),
            since_speech=round(max(0.0, self.last - self.said), 1),
            pressure=round(self.state[-1], 4),
            dominant=LABELS[k] if self.state[k] > 0.31 else "留意",
            activation=round(self.state[k], 4),
            considering=self.choice != "stay",
            sent=self.sends,
            depth=self.depth,
            turn=self.context.turn,
            sources=list(self.context.refs),
        )


def read(c, day, out):
    turn = c.turn
    signal = out.get("intention") or out.get("signal")
    report = out.get("affective") or {}
    active = bool(report.get("active"))
    hold = (
        signal in ("listen", "pause", "silence", "bye")
        or c.floor_action != "pass"
        or c.active_role != "none"
        or (
            active
            and (
                report.get("action") in ("listen", "silence")
                or report.get("preference") in ("listen", "silence")
            )
        )
    )
    if out.get("style") == "interaction":
        hold = hold or out["operation"]["angle"] in (
            "mismatch",
            "ambiguous",
            "less_direct",
            "only_unknown",
            "unclear",
            "unsure",
        )
    if out.get("style") == "request":
        hold = hold or out["operation"]["action"] in (
            "tease",
            "decline",
            "offer",
            "ack",
            "cancel",
            "describe",
            "clarify",
            "why",
            "unresolved",
            "quiet",
        )
    if out.get("style") in ("purpose", "conversation"):
        hold = hold or out["operation"]["invited"]
    if out.get("style") == "action_follow":
        # Prompting for an explanation yields the floor, not attention.
        hold = hold or out["operation"]["intent"] in (
            "release",
            "curious",
            "guess",
            "known",
            "deny_guess",
        )
    mood = "neutral"
    concern = delight = 0.0
    company = 0.0
    interest = 0.12
    image = 0.29
    topic = row = None
    adjacent = ()
    sources = ()
    if (
        active
        and report.get("user") in FEELINGS[1:]
        and report.get("action") in ("empathize", "advice", "listen", "silence")
    ):
        mood = CORE[FEELINGS.index(report["user"])]
        sources = tuple(i for i in report["sources"] if type(i) is int and 0 < i <= turn)
        amplitude = report.get("confidence", 1.0)
        if report["user"] in ("sad", "lonely", "hurt", "worried", "afraid", "tired", "angry", "nervous"):
            concern = amplitude
        elif report["user"] in ("happy", "relieved"):
            delight = amplitude
    elif signal in ("lonely", "sad", "angry", "anxious", "happy", "relieved") and not active:
        mood = signal
        amplitude = out.get("confidence", 0.85)
        if mood in ("happy", "relieved"):
            delight = amplitude
        else:
            concern = amplitude
        sources = (turn,)
    if out.get("style") == "conversation" and out["operation"]["intent"] == "relationship":
        op = out["operation"]
        sources = tuple(out.get("sources", ()))
        # Only a user statement about themselves signals affect. Asking about
        # the agent's own feelings must never change the user's mood.
        if op["form"] == "state" and tuple(op["relation"][:2]) == ("user", "user"):
            if op["relation"][2] == "cold":
                concern = op["confidence"]
            else:
                delight = op["confidence"]
    if out.get("style") == "conversation" and out["operation"]["intent"] == "join":
        company = 0.87
        sources = tuple(out.get("sources", ()))
    if signal in ("companion", "affection", "lonely", "stories", "imagine", "greet") or out.get(
        "style"
    ) in ("company", "companion"):
        company = 0.92 if signal not in ("greet", "imagine", "stories") else 0.61
        image = 0.90 if signal in ("stories", "imagine") else 0.48
        sources = sources or (turn,)
    if out.get("style") == "occasion" and (out.get("operation") or {}).get("event") in (
        "record",
        "append",
        "amend",
    ):
        row = c.diary.rows[-1]
        topic = next((row.get(k) for k in ("activity", "food", "place") if row.get(k)), None)
        if topic:
            from .resonance_review import neighbors

            interest = row.reliability
            sources = topic.witnesses
            adjacent = neighbors(c.system.occasions, c.diary, row)
    if (
        signal in ("other", "topic", "greet")
        and not sources
        and out.get("style") not in ("verbatim", "quantity")
    ):
        # Ungrounded imagery is never represented as an observation.
        image = 0.78
    return Context(
        turn,
        day,
        (concern, delight, company, interest, image),
        sources,
        mood,
        hold,
        topic,
        row,
        adjacent,
        getattr(c, "active_role", "none"),
    )


def step(model, f, now, *, writing=False, feedback=False, busy=False, enabled=True):
    ctx = f.context
    silence = max(0.0, now - f.said)
    if any(getattr(n, "regulation", None) for n in f.notions):
        from .word_adjustment_session import tempo

        silence *= tempo(f.notions, ctx.turn, ctx.role, now)
    age = 1.0 - exp(-silence / 38.0)
    dt = 0.0 if writing or feedback else max(0.0, now - f.last)
    cues = ctx.signals
    evidence = bool(ctx.refs) or (ctx.turn > 0 and cues[-1] > 0.5)
    facts = (
        *cues,
        float(writing),
        float(feedback),
        min(f.sends, 4) / 4.0,
        float(busy),
        float(enabled and not ctx.hold),
        age,
        float(evidence),
    )
    decision = model.advance(f.state, facts, dt)
    return replace(
        f,
        last=now,
        state=decision.state,
        checks=f.checks + 1,
        choice=decision.act,
        certainty=decision.confidence,
        depth=decision.depth,
    )


def observe(model, flow, c, day, out, now):
    if getattr(c.system, "action_cue", None) is not None:
        from .action_follow import observe_action

        flow = replace(flow, actions=observe_action(flow, day, c, out, now))
    reader = getattr(c.system, "novelty", None)
    if reader is not None and out.get("text") and (not out.get("tick") or out.get("voluntary")):
        flow = replace(flow, spoken=(*flow.spoken, reader.trace(out["text"]))[-4:])
    if not out.get("tick"):
        context = read(c, day, out)
        if getattr(c.system, "turn_link", None) is not None:
            from .turn_link_session import observe as listen

            flow = replace(flow, links=listen(flow.links, c, day, out, now), delivered_tone="none")
        if getattr(c.system, "role_follow", None):
            from .role_follow_session import observe as scene

            flow = replace(flow, cast=scene(flow, c, context, out, now))
        if getattr(c.system, "reception", None) is not None:
            from .reception_binding import observe as bind
            from .reception_session import marker

            flow = replace(flow, support=bind(flow, c, day, out, now))
            context = replace(context, delivery=marker(out))
        if getattr(c.system, "joint_voice", None) is not None:
            from .joint_session import remember

            flow = replace(flow, notions=remember(flow, day, c, out, context, now))
        if getattr(c.system, "continuity", None) is not None:
            from .invite_session import update

            flow, context = update(c, flow, context, out, now)
        f = replace(
            flow, context=context, heard=now, said=now, sends=0, prior=flow.state, reviewed=(), plan=(),
            last_send=(), send_refs=(),
        )
        return step(model, f, now, writing=True)
    if out.get("text") and out.get("voluntary"):
        if getattr(c.system, "role_follow", None):
            from .role_follow_session import delivered

            flow = replace(flow, cast=delivered(flow.cast, out))
        if getattr(c.system, "turn_link", None) is not None:
            from .turn_link_session import sent

            flow = replace(flow, delivered_tone=sent(out, c.active_role))
        if getattr(c.system, "inquiry", None):
            line = out["text"]
            valid = out.get("ended") and not out.get("corrected") and len(line) <= 384
            flow = replace(
                flow,
                last_send=tuple(map(ord, line)) if valid else (),
                send_refs=tuple(n for n in out.get("sources", ()) if type(n) is int and 0 < n <= c.turn),
            )
        return step(model, replace(flow, said=now, sends=flow.sends + 1, plan=()), now, feedback=True)
    return flow


def hold(frame):
    return bool(
        frame.doing
        or frame.pending
        or frame.role != "none"
        or (frame.episode and not frame.episode.complete)
        or any(i.unresolved and i not in frame.seen for i in frame.agenda)
    )


@dataclass(frozen=True)
class Offer:
    epoch: int
    flow: Flow

    def attach(self, c, day, stream, auto):
        if not (
            auto
            and stream.ready
            and self.epoch == stream.epoch
            and self.flow is stream.flow
            and self.current(c, day)
        ):
            return False
        c.impulse_offer = self
        return True

    def current(self, c, day):
        ctx = self.flow.context
        return (
            ctx.turn
            and ctx.turn == c.turn
            and ctx.day == day.toordinal()
            and not ctx.hold
            and c.floor_action == "pass"
            and c.active_role == "none"
            and c.simulation is None
            and not c.delayed
            and c.subject is None
            and not c.occasion_ready
            and not (c.diary and c.diary.pending)
            and not getattr(c.tape, "mode", None)
            and self.flow.choice != "stay"
        )


def compose(system, f, motive, topic):
    from .dialogue_voice import VARIANTS

    def one(k):
        return system.impulse_voice.express(motive, f.context.mood, f.context.turn + f.sends + k, topic)

    if f.plan and f.plan[0] == motive:
        k = f.plan[1]
        return (one(k) if k >= 0 else ""), k
    if system.novelty is None or not f.spoken:
        return one(0), 0
    variants = [one(k) for k in range(VARIANTS)]
    text = system.novelty.select(variants, f.spoken)
    return text, variants.index(text) if text else -1


def across(c, f):
    """A recalled bridge can shape the words, never the decision to speak."""
    ctx = f.context
    if not (
        f.choice == "curiosity"
        and "bridge" in f.reviewed
        and ctx.adjacent
        and not f.sends
        and c.system.link_voice
    ):
        return "", []
    from .dialogue_voice import VARIANTS
    from .resonance_review import evidence

    _, _, old, new = ctx.adjacent
    if new is not ctx.topic or not all(
        any(k is cell for row in c.diary.rows for k in row.cells) for cell in ctx.adjacent
    ):
        return "", []
    before, now = map(c.system.occasions.decode, (old, new))
    options = (
        c.system.link_voice.express(new.field, before, now, ctx.turn + j) for j in range(VARIANTS)
    )
    text = c.system.novelty.select(options, f.spoken)
    return (text, evidence(ctx.adjacent)) if text else ("", [])


def draft(c, day, out, offer):
    c.impulse_offer = None
    if not offer.current(c, day) or out.get("text") or out.get("device") or out.get("pending_focus"):
        return out
    f = offer.flow
    ctx = f.context
    topic = ""
    if f.choice == "curiosity":
        if ctx.topic is None:
            return out
        if c.diary is None or not any(ctx.topic is cell for row in c.diary.rows for cell in row.cells):
            return out
        topic = c.system.occasions.decode(ctx.topic)
    text, bridge = across(c, f)
    if not text:
        text, _ = compose(c.system, f, f.choice, topic)
    if not text:
        return out
    fiction = f.choice == "imagination"
    if fiction:
        text += c.system.impulse_composer.make(ctx.mood)
    elif not ctx.refs or f.choice not in MOTIVES or ctx.signals[MOTIVES.index(f.choice)] <= 0.0:
        return out
    refs = [] if fiction else bridge or list(ctx.refs)
    details = f.public()
    details.update(sources=refs, bridge=bool(bridge))
    out.update(
        text=text,
        style="impulse",
        channel="speak",
        activity="act",
        pace="rest",
        voluntary=True,
        outgoing=True,
        ended=True,
        sources=refs,
        source=refs[0] if refs else None,
        linked=bool(refs),
        track="affect" if not topic else "episode",
        intention="impulse",
        confidence=f.certainty,
        delivery=f.certainty,
        pending_focus=False,
        operation=dict(
            event="impulse", motive=f.choice, confidence=f.certainty, fiction=fiction, **details
        ),
    )
    return out
