"""Condition computation on current demands, independent of the speech channel.

A small learned value function prices three depths of attention, spontaneous
composition, and rest. It never receives words, message identifiers or a
clock time. All changing state is scoped to one live conversation.
"""

from dataclasses import dataclass

import torch
from torch import nn

FIELDS = (
    "available",
    "load",
    "unfinished",
    "conflict",
    "depth",
    "activity",
    "plan",
    "feeling",
    "recent",
    "pause",
    "fatigue",
    "freshness",
    "speaking",
)
CHOICES = ("rest", "wander", "low", "normal", "deep")
LEVELS = CHOICES[2:]


class Tempo(nn.Module):
    def __init__(self):
        super().__init__()
        self.core = nn.Sequential(nn.Linear(len(FIELDS), 64), nn.SiLU(), nn.Linear(64, 48), nn.SiLU())
        self.values = nn.Linear(48, len(CHOICES))
        self.clock = nn.Linear(48, 1)

    def forward(self, x):
        z = self.core(x)
        return self.values(z), self.clock(z).squeeze(-1).sigmoid()

    @classmethod
    def load(cls, name="n1_tempo"):
        from .neural_dialogue import restore

        state = restore(name)
        if state["schema"] != (FIELDS, CHOICES):
            raise ValueError("wrong attention features")
        model = cls()
        model.load_state_dict(state["model"])
        return model.eval()


@dataclass(frozen=True)
class Pulse:
    # Last user event and achieved work, not a count of questions.
    changed: float
    last: float
    wandered: float | None = None
    fatigue: float = 0.0
    quiet: int = 0
    recent: tuple = ()

    def advance(self, now, action, kind, sketch=None):
        dt = max(0.0, now - self.last)
        cost = {"deep": 0.17, "normal": 0.105, "low": 0.04, "wander": 0.19, "rest": 0.0}[action]
        wandering = kind == "wander"
        recent = (*self.recent, sketch)[-12:] if wandering and sketch else self.recent
        return Pulse(
            self.changed,
            now,
            now if wandering else self.wandered,
            min(1.0, self.fatigue * 0.5 ** (dt / 8.0) + cost),
            min(15, self.quiet + 1) if kind == "quiet" else 0,
            recent,
        )

    def input(self, now):
        # Keep short fatigue and diversity history. Starting a new task resets
        # its idle age. Changing profiles or dates constructs a new Pulse.
        return Pulse(now, self.last, self.wandered, self.fatigue, 0, self.recent)


@dataclass(frozen=True)
class Choice:
    action: str
    level: str
    delay: float
    score: float
    context: tuple


def observations(frame, state, now, joining=False):
    # Resident agenda items keep background attention alive after a first pass.
    # Seeing an item changes its novelty weight; it does not make the topic
    # disappear from thought. Completed recall/episode work is still retired.
    resident = [
        i
        for i in frame.agenda
        if not (i.kind == "recollect" and frame.recall)
        and not (i.kind == "episode" and getattr(frame.episode, "complete", False))
    ]
    live = bool(resident)
    conflict = any(i.conflict for i in resident)
    unfinished = any(i.unresolved for i in resident)
    depth = max((0.75 + 0.25 * (i.step - 1) / 3 for i in resident if i.kind == "recollect"), default=0.0)
    # Affect belongs to a participant and has a limited lifetime in the
    # attention stream. Intensity is not a guess about a person's identity.
    feeling = 0.0
    if frame.affect is not None and any(i.kind == "emotion" for i in resident):
        from .affective_memory import N

        peaks = frame.affect.rows[0, : 2 * N].reshape(2, N)[:, 1:].amax()
        feeling = float(peaks.clamp(0, 1))
    elapsed = max(0.0, now - state.changed)
    since = max(0.0, now - state.wandered) if state.wandered is not None else None
    idle = 1.0 - 0.5 ** (elapsed / (6.0 if not frame.turn else 21.0))
    novelty = 1.0 if since is None else 1.0 - 0.5 ** (since / 47.0)
    fatigue = state.fatigue * 0.5 ** (max(0.0, now - state.last) / 8.0)
    # An unresolved or conflicting item remains a real cognitive load when it
    # is revisited. Ordinary known material still decays after first review,
    # so the learned tempo model can distinguish routine refresh from hard work.
    weighted = sum(
        1.0 if item.unresolved or item.conflict else (0.42 if item in frame.seen else 1.0)
        for item in resident
    )
    return (
        float(live),
        min(1.0, weighted / 5.0),
        float(unfinished),
        float(conflict),
        depth,
        float(frame.doing),
        float(frame.pending),
        feeling,
        0.0 if not frame.turn else 0.5 ** (elapsed / 14.0),
        idle,
        fatigue,
        novelty,
        float(joining),
    )


@torch.inference_mode()
def choose(model, frame, state, now, setting, joining=False):
    fields = observations(frame, state, now, joining)
    q, clock = model(torch.tensor([fields]))
    # Permissions are separate from utility. A free association has no
    # authority to interrupt foreground output or change a memory.
    q = q[0]
    if not fields[0]:
        q[2:] = -torch.inf
    if joining:
        q[1] = -torch.inf
    action = CHOICES[int(q.argmax())]
    level = action if action in LEVELS else "low"
    if setting != "auto":
        if setting not in LEVELS:
            raise ValueError("unknown computation level")
        level = setting
        if fields[0]:
            action = setting
    # A timer wakes a model check only. It never triggers a message by itself.
    speed = float(clock.item())
    if action == "rest" or action == "wander":
        delay = (2.7 + 5.8 * (1 - speed)) * (1 + min(3, state.quiet) * 0.28)
    else:
        delay = 0.44 + 2.90 * (1 - speed) ** 2
    return Choice(action, level, delay, float(q[CHOICES.index(action)]), fields)
