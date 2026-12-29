"""Condition an invited reply and the next quiet period on a common learned state."""

import time
from dataclasses import dataclass, replace

from .concern_context import Thread
from .dialogue_state import MOODS
from .impulse_session import compose


@dataclass(frozen=True)
class Contribution:
    text: str
    sources: tuple
    act: str
    angle: str
    confidence: float

    def report(self):
        return dict(
            event="invitation",
            confidence=self.confidence,
            request=self.act,
            angle=self.angle,
            prior=len(self.sources) - 1,
        )


def receipt(c, variant):
    import torch
    from torch.nn import functional as F

    from .dialogue_state import MAX_NAME, ROLES, STYLES
    from .dialogue_voice import VARIANTS

    def code(k, n):
        return F.one_hot(torch.tensor([k]), n).float()

    line, done = c.model.decoder.generate(
        code(STYLES.index("listen"), len(STYLES)),
        code(0, len(ROLES)),
        code(0, len(MOODS)),
        code(variant % VARIANTS, VARIANTS),
        torch.zeros(1, MAX_NAME, dtype=torch.long),
    )[0]
    return line if done else ""


def invitation(c, text, day, flow, variant, now=None):
    """Use an invite only if the speaker and the current floor are clear."""
    if (
        c.simulation is not None
        or c.delayed
        or c.floor_action not in ("pass", "single")
        or c.active_role != "none"
    ):
        return None
    system = c.system
    kind, p = system.invitation.readout(text)
    if (
        kind
        in ("ability", "thinking", "withhold", "withdraw", "unsure", "solitude", "difficulty", "check")
        and p >= 0.93
    ):
        angle = ("on" if c.allow_speech else "muted") if kind == "ability" else kind
        options = system.invite_voice.alternatives(angle, "neutral", variant)
        if options:
            return Contribution(options[0], (c.turn + 1,), kind, angle, round(p, 6))
    if kind == "take" and p >= 0.93:
        words = receipt(c, variant)
        return Contribution(words, (c.turn + 1,), kind, "listen", round(p, 6)) if words else None
    if kind not in ("invite", "new_topic") or p < 0.95:
        return None
    turn = c.turn + 1
    if not flow or flow.context.day != day or flow.context.turn != c.turn:
        flow = None
    prior = flow.connection if flow else Thread()
    fresh = kind == "new_topic"
    t, angle, _, _ = system.continuity.move(
        prior, "fresh" if fresh else "invitation", time.monotonic() if now is None else now, turn
    )
    if fresh and angle != "fresh":
        return None
    message = ""
    refs = ()
    if angle == "episode":
        if (
            flow
            and t.refs
            and flow.context.topic is not None
            and c.diary
            and any(flow.context.topic is cell for row in c.diary.rows for cell in row.cells)
        ):
            topic = system.occasions.decode(flow.context.topic)
            message, _ = compose(system, flow, "curiosity", topic)
            refs = t.refs
        if not message:
            angle = "chat"
            refs = ()
    elif angle in ("empathy", "delight"):
        refs = t.refs
        if not refs or t.affect() == "neutral":
            angle = "chat"
            refs = ()
    elif angle == "bond":
        refs = t.personal or prior.personal
        if not refs:
            angle = "chat"
    if not message:
        options = system.invite_voice.alternatives(angle, t.affect(), variant)
        if not options:
            return None
        message = system.novelty.select(options, flow.spoken if flow else ())
        if not message:
            message = options[0]
    return Contribution(message, (*refs, turn), kind, angle, round(p, 6))


def event(c, context, out):
    style = out.get("style")
    active = out.get("intention")
    if context.hold or c.active_role != "none":
        return "stop"
    if out.get("corrected") or active in ("deny", "correct"):
        return "correction"
    if style == "invitation":
        return "fresh" if out["operation"]["request"] == "new_topic" else "invitation"
    if context.topic is not None:
        return "event"
    if context.mood != "neutral" and context.refs and max(context.signals[:2]) > 0.0:
        return "affect"
    op = out.get("operation") or {}
    if (
        style == "conversation"
        and op.get("intent") == "relationship"
        and tuple(op.get("relation", ())) == ("agent", "user", "warm")
        and op.get("form") != "ask"
    ):
        return "bond"
    if style in ("affection", "affinity_why", "mutual", "companion") or active in (
        "affection",
        "companion",
    ):
        return "bond"
    return "other"


def update(c, flow, context, out, now):
    kind = event(c, context, out)
    system = c.system
    strength = context.signals[1] if context.mood in ("happy", "relieved") else context.signals[0]
    bond = kind in ("bond", "invitation")
    prior = flow.connection
    repeated = prior.affect() == context.mood and context.mood != "neutral"
    nested, angle, risk, mode = system.continuity.move(
        prior,
        kind,
        now,
        context.turn,
        mood=context.mood,
        strength=max(0.75, min(1.0, strength)) if kind == "affect" else 0.96,
        refs=context.refs,
        prior_message=flow.sends > 0,
        seen=repeated,
    )
    if kind == "invitation" and angle == "bond" and prior.personal:
        nested = replace(nested, personal=prior.personal)
    if kind == "affect" and mode == "extend" and nested.refs:
        context = replace(context, refs=nested.refs)
    elif bond:
        refs = tuple(dict.fromkeys((*nested.refs, *nested.personal, context.turn)))
        mood = nested.affect()
        if nested.refs and angle in ("empathy", "delight") and mood in MOODS[1:]:
            strength = nested.weights[MOODS.index(mood)]
            cues = (
                strength if angle == "empathy" else 0.0,
                strength if angle == "delight" else 0.0,
                0.52,
                0.10,
                0.12,
            )
            context = replace(context, refs=refs, mood=mood, signals=cues)
        else:
            # Keep the live companion cue and its imagery. A social
            # transition must not flatten every first contact and every
            # subsequent invitation to the same drive vector.
            concern, joy, company, interest, image = context.signals
            signals = concern, joy, max(company, nested.weights[-2]), interest, image
            context = replace(context, refs=refs, signals=signals)
    return replace(flow, connection=nested, overlap=risk), context


def revisit(system, flow, out, variant, entity):
    """Listen to our own last acts before taking a second voluntary turn."""
    if not flow or not flow.spoken or not out.get("text") or not out.get("voluntary"):
        return
    style = out["style"]
    if not (style.startswith(("warm_", "step_")) or style == "share"):
        return
    if flow.overlap > 0.8:
        choice = ""
    else:
        candidates = [out["text"]]
        first = system.novelty.select(candidates, flow.spoken)
        if first:
            return
        for j in range(1, 4):
            words, done = system.express(style, (variant + j) % 4, entity)
            if done:
                candidates.append(words)
        choice = system.novelty.select(candidates, flow.spoken)
    if choice:
        out.update(text=choice, ended=True)
    else:
        out.update(
            text="",
            channel="quiet",
            style="quiet",
            source=None,
            sources=[],
            ended=True,
            voluntary=False,
            outgoing=False,
            delivery=0.0,
            pace="rest",
            activity="wait",
            linked=False,
        )
    out["reconsidered"] = True
