"""Ground statements about response style in an actual, locally witnessed answer.

The feedback interpreter does not choose whether to execute. A subsequent
fresh request lets the same willingness network read its local state, with
and without a learned preference. An evaluation never repeats an action.
"""

from dataclasses import dataclass
from time import monotonic

from .interaction_influence import Influence
from .interaction_memory import Interaction
from .interaction_read import Assessment
from .interaction_synapses import WIDTH, Synapses
from .interaction_voice import Acknowledge
from .willingness import FEATURES, Disposition

READER = "n1_interaction_topics"
THRESHOLD = 0.976


@dataclass(frozen=True)
class Review:
    turn: int
    day: int
    now: float
    role: str
    action: int
    previous: Interaction
    temper: object


@dataclass(frozen=True)
class Report:
    operation: dict
    text: str
    sources: tuple
    memory: Interaction
    revision: Review | None
    disposition: object

    def report(self):
        return self.operation


def metric(c, day):
    bank = getattr(c, "interaction_memory", None) or Interaction()
    net = c.system.interaction.synapses
    current = bank.read(net, c.active_role, day)
    row = next((r for r in bank.columns if r.role == c.active_role), None)
    return dict(
        role=c.active_role,
        days=current.days,
        pending=bool(row and row.vote is not None),
        split=bool(row and row.vote == 0),
        parameters=sum(2 * WIDTH for r in bank.columns if r.marks),
        choice=current.choice,
        sources=list(current.refs),
    )


def preference(kind, feeling):
    # Less direct does not imply a desire to be teased.
    if feeling == "dislike":
        return ("less_direct", 0) if kind == "direct" else ("less_play", -1)
    return (kind, 1 if kind == "play" else -1)


def nudge(policy, role, day, t, at, prior, sign):
    if not sign:
        return prior
    old = (0.0, 0.0)
    if (
        prior
        and prior.role == role
        and prior.day == day
        and 0 <= at - prior.at < 600
        and 0 < t - prior.turn <= 6
    ):
        old = prior.state
    _, _, state = policy.choose(
        role, "play" if sign == 1 else "serious", old, **dict.fromkeys(FEATURES, 0.0)
    )
    return Disposition(state, role, t, day, at, t)


@dataclass(frozen=True)
class Feedback:
    model: Assessment
    voice: Acknowledge
    synapses: Synapses
    gate: Influence

    @classmethod
    def load(cls):
        return cls(Assessment.load(READER), Acknowledge.load(), Synapses.load(), Influence.load())

    def propose(self, c, text, day, variant, *, now=None):
        if (
            c.simulation is not None
            or c.floor_action not in ("pass", "single")
            or c.suspended
            or c.delayed
        ):
            return
        now = monotonic() if now is None else now
        t = c.turn + 1
        role = c.active_role
        last = c.request_record
        recent = bool(
            last
            and last.turn == c.turn
            and last.role == role
            and last.day == day
            and last.decision in ("answer", "tease")
            and 0 <= now - last.time < 600
            and (last.decision != "answer" or last.result is not None)
        )
        rev = c.interaction_review
        can_revise = bool(
            rev
            and last is not None
            and rev.turn == c.turn
            and rev.day == day
            and rev.role == role
            and 0 <= now - rev.now < 600
        )
        bank = c.interaction_memory or Interaction()
        sense = self.model.read(text)
        s = sense.scope
        if not sense.valid() or sense.score < THRESHOLD or s == "other":
            return
        refs = []
        origin = None
        saved = False
        transient = c.disposition
        prior = None
        sign = 0
        if s == "query":
            view = bank.read(self.synapses, role, day)
            refs.extend(view.refs)
            angle = "usual_" + view.choice if view.choice != "unknown" else "unclear"
        elif s == "withdraw" and can_revise:
            angle = "rollback"
            refs.extend([rev.action, rev.turn])
            bank, transient = rev.previous, rev.temper
        elif s == "review" and recent and getattr(getattr(c, "live_flow", None), "sends", 0):
            # A voluntary message does not increment the user turn. "Your
            # last reply" is no longer unambiguously the recorded action.
            angle = "unsure"
        elif s in ("preference", "review", "correct", "temporary"):
            if can_revise and s == "correct":
                origin = rev.action
                bank, transient = rev.previous, rev.temper
                refs.extend([origin, rev.turn])
            elif recent and s != "correct":
                origin = last.turn
                refs.append(last.turn)
            else:
                return
            served = "direct" if last.decision == "answer" else "play"
            kind = sense.kind if sense.kind != "this" else served
            angle, sign = preference(kind, sense.feeling)
            if s == "review" and kind != served:
                angle, sign = "mismatch", 0
            if s == "temporary":
                angle = {1: "only_play", -1: "only_direct", 0: "only_unknown"}[sign]
            elif sign:
                prior = Review(t, day, now, role, origin, bank, transient)
                bank = bank.observe(self.synapses, role, day, origin, t, sign)
                saved = True
                if s == "correct":
                    angle = "replay" if sign == 1 else "redirect"
                elif next(col.vote for col in bank.columns if col.role == role) == 0:
                    angle = "temporary_conflict"
            elif s == "correct":
                angle = "ambiguous"
            transient = nudge(c.system.tasks.policy, role, day, t, now, transient, sign)
        else:
            return
        words = self.voice.say(angle, role, variant)
        if not words:
            return
        refs.append(t)
        op = dict(
            event="interaction",
            intent=s,
            angle=angle,
            confidence=round(sense.score, 6),
            target=sense.kind,
            feeling=sense.feeling,
            linked_turn=origin,
            observed=saved,
            temporary=s == "temporary",
            revised=bool(s == "correct" or angle == "rollback"),
            executed=False,
        )
        return Report(op, words, tuple(dict.fromkeys(refs)), bank, prior, transient)

    def adjust(self, c, day, attitude, temper, features, *, eligible):
        bank = c.interaction_memory
        if not bank or not eligible:
            return temper.state, None
        p = bank.read(self.synapses, c.active_role, day)
        state, w = self.gate.adjust(
            p, attitude, temper.state, features, eligible=eligible, explicit=bool(temper.source)
        )
        if not w:
            return temper.state, None
        return state, dict(choice=p.choice, days=p.days, strength=round(w, 6), sources=list(p.refs))
