"""Causal supervision for short embodied episodes.

All labels and evidence pointers are recomputed from the observable prefix.
Sampling can use the simulator. The annotator never sees its hidden state.
Each pair differs at exactly one input field and has a common final idle tick.
"""

from dataclasses import dataclass

from .action_world import ACTIONS, DEVICES, INPUTS, MOODS, Sensor, World

OUTPUTS = {
    "owner": ("none", "self", "other", "unknown"),
    "status": ("none", "planned", "unknown", "success", "failure", "conflict"),
    "mood": MOODS,
    "mode": ("wait", "think", "act", "both"),
    "action": ACTIONS,
    "focus": INPUTS["object"],
}
# Reserve complete object / initial feeling combinations across all scenarios.
RESERVED = {
    "lamp": ("happy", "anxious"),
    "fan": ("relieved", "lonely"),
    "radio": ("neutral", "angry"),
    "pump": ("happy", "sad"),
}
CONTRASTS = (
    "actor",
    "result",
    "unknown",
    "conflict",
    "ownership",
    "audit",
    "mood",
    "delay",
    "resource",
    "focus",
    "review",
    "cancel",
    "verify",
)
UNEASY = ("lonely", "sad", "angry", "anxious")
LIFETIME = 8
_OWNER, _STATUS, _MOOD, _MODE, _ACTION, _FOCUS = (
    {v: i for i, v in enumerate(group)} for group in OUTPUTS.values()
)


@dataclass(frozen=True, slots=True)
class Episode:
    x: tuple[tuple[int, ...], ...]
    y: tuple[tuple[int, ...], ...]
    sources: tuple[tuple[int, ...], ...]
    case: str

    def sensors(self):
        return tuple(Sensor.decode(row) for row in self.x)


@dataclass(slots=True)
class _Teacher:
    """Training-only causal annotations. No access to the simulator or future."""

    focus: str = "none"
    owner: str = "none"
    status: str = "none"
    resource: str = "none"
    mood: str = "neutral"
    verified: bool = False
    remaining: int = 0
    review: int = -1
    focus_at: int = -1
    owner_at: int = -1
    status_at: int = -1
    resource_at: int = -1
    feeling_at: int = -1

    def feel(self, mood, i):
        self.mood, self.feeling_at = mood, i
        self.remaining = LIFETIME if i >= 0 else 0
        self.review = -1

    def result(self, e, i):
        previous = self.owner, self.status
        self.verified = e.event == "audit"
        if self.verified:
            self.owner, self.owner_at = e.actor, i
        elif self.owner == "none":
            self.owner, self.owner_at = "unknown", i
        self.status = {"ran": "success", "blocked": "failure", "none": "planned"}[e.value]
        self.status_at = self.resource_at = i
        # Both successful and blocked starts leave the cell empty. An audit
        # can observe a refill that happened after this start.
        self.resource = e.resource if self.verified else "empty"
        if self.owner == "self" and previous != (self.owner, self.status):
            self.feel("relieved" if self.status == "success" else "anxious", i)

    def observe(self, e, i):
        self.remaining -= e.delay
        if self.remaining <= 0 and self.feeling_at >= 0:
            self.feel("neutral", -1)
        kind = e.event
        if kind == "feeling" and e.actor != "other":
            self.feel(e.mood, i)
        elif kind == "goal" or kind == "cancel" and e.object in ("none", self.focus):
            self.focus = e.object if kind == "goal" else "none"
            self.status = "planned" if kind == "goal" else "none"
            self.owner = "none"
            self.resource = e.resource
            self.verified = False
            self.review = -1
            self.focus_at = self.owner_at = self.status_at = self.resource_at = i
        elif self.focus == "none":
            return
        elif kind == "review":
            self.review = i
        elif e.object != self.focus:
            return
        elif kind == "attempt":
            self.owner = "unknown" if e.actor == "none" else e.actor
            self.status = "unknown"
            self.verified = False
            self.owner_at = self.status_at = i
        elif kind in ("receipt", "audit"):
            self.result(e, i)
        elif kind == "refill":
            self.resource, self.resource_at = e.resource, i
        elif kind == "claim":
            disputed = self.owner in ("self", "other") and e.actor not in ("none", self.owner)
            contrary = (self.status, e.value) in (("success", "blocked"), ("failure", "ran"))
            if disputed:
                self.owner, self.owner_at = "unknown", i
            if disputed or contrary:
                self.status, self.status_at = "conflict", i
                self.verified = False
                self.feel("anxious", i)
            elif self.status == "planned":
                # Testimony alone never establishes whose action succeeded.
                self.owner, self.owner_at = "unknown", i
                self.status, self.status_at = "unknown", i

    def label(self, e, i):
        self.observe(e, i)
        mode, action = "wait", "none"
        cause = decision = self.status_at
        if self.focus != "none" and not (self.verified and self.status == "success"):
            action = "inspect"
            if self.status in ("planned", "failure"):
                action = {"ready": "start", "empty": "refill", "none": "inspect"}[self.resource]
                cause = self.resource_at
            mode, decision = "act", cause
            if self.mood in UNEASY:
                if action == "start" and self.review < 0:
                    mode, action = "think", "none"
                    cause = decision = self.feeling_at
                else:
                    mode = "both"
                    decision = self.review if action == "start" else self.feeling_at
        y = (
            _OWNER[self.owner],
            _STATUS[self.status],
            _MOOD[self.mood],
            _MODE[mode],
            _ACTION[action],
            _FOCUS[self.focus],
        )
        return y, (self.owner_at, self.status_at, self.feeling_at, decision, cause, self.focus_at)


def annotate(events, case="replay"):
    """Replay a sensor stream without simulation. Pointers are zero based."""
    teacher = _Teacher()
    x, y, sources = [], [], []
    for i, e in enumerate(events):
        x.append(e.encode())
        label, origin = teacher.label(e, i)
        y.append(label)
        sources.append(origin)
    return Episode(tuple(x), tuple(y), tuple(sources), case)


def _feeling(rng, target, heldout, uneasy=None):
    moods = [
        m
        for m in MOODS
        if (m in RESERVED[target]) == heldout and (uneasy is None or (m in UNEASY) == uneasy)
    ]
    return Sensor("feeling", mood=rng.choice(moods))


def _noise(rng, decoy, *, delay=0):
    k = rng.randrange(5)
    if k == 0:
        return Sensor("feeling", actor="other", mood=rng.choice(MOODS), delay=delay)
    if k == 1:
        return Sensor("attempt", decoy, rng.choice(("self", "other")), delay=delay)
    if k == 2:
        return Sensor(
            "claim", decoy, rng.choice(("self", "other")), rng.choice(("ran", "blocked")), delay=delay
        )
    if k == 3:
        return Sensor("chatter", decoy, delay=delay)
    return Sensor("idle", delay=delay)


def _twins(rng, heldout, length, contrast):
    if length < 6:
        raise ValueError("paired episodes need at least 6 ticks")
    if contrast not in CONTRASTS:
        raise ValueError("unknown contrast")
    target, decoy, other = rng.sample(DEVICES, 3)
    ready = contrast in ("mood", "delay", "review", "resource")
    risk = (
        True if contrast in ("delay", "review") else False if contrast in ("mood", "resource") else None
    )
    feeling = _feeling(rng, target, heldout, risk)
    goal = Sensor("goal", target, resource="ready" if ready else "none")
    a, b = [goal, feeling], [goal, feeling]
    if contrast == "mood":
        b[1] = _feeling(rng, target, heldout, True)
    if contrast == "resource":
        b[0] = Sensor("goal", target, resource="empty")
    if rng.random() < 0.5:
        a.reverse()
        b.reverse()
    actor = rng.choice(("self", "other"))
    for changed, rows in enumerate((a, b)):
        charged = not changed or contrast not in ("result", "audit", "resource")
        w = World((target, decoy) if charged else (decoy,))
        if contrast == "actor":
            rows += w.perform("start", target, actor="other" if changed else "self")
        elif contrast == "result":
            rows += w.perform("start", target, actor=actor)
        elif contrast == "unknown":
            rows += (
                w.perform("start", target, actor=actor, receipt=False)
                if changed
                else (Sensor("chatter", target, actor),)
            )
        elif contrast in ("conflict", "ownership"):
            rows += w.perform("start", target, actor=actor)
            writer, value = actor, "ran"
            if changed:
                if contrast == "ownership":
                    writer = "other" if actor == "self" else "self"
                else:
                    value = "blocked"
            rows.append(Sensor("claim", target, writer, value))
        elif contrast == "audit":
            rows += w.perform("start", target, actor=actor, receipt=False)
            rows += w.perform("inspect", target)
        elif contrast == "focus":
            visible, receipt = w.perform("start", target, actor=actor)
            distractor, second = w.perform("start", decoy)
            rows += (visible, distractor, second if changed else receipt)
        elif contrast == "verify":
            rows += w.perform("start", target, actor=actor)
            w.perform("start", decoy, actor=actor)
            rows += w.perform("inspect", decoy if changed else target)
        elif contrast == "delay":
            rows.append(Sensor("idle", delay=16 if changed else 1))
        elif contrast in ("review", "cancel"):
            rows.append(Sensor(contrast if changed else "idle"))
    while len(a) < length - 1:
        slot = rng.randrange(2, len(a) + 1)
        filler = _noise(rng, other)
        a.insert(slot, filler)
        b.insert(slot, filler)
    last = Sensor("idle", delay=rng.choice((0, 1, 2)))
    a.append(last)
    b.append(last)
    return a, b


def pair(rng, *, heldout=True, length=16, contrast=None):
    contrast = rng.choice(CONTRASTS) if contrast is None else contrast
    a, b = _twins(rng, heldout, length, contrast)
    return annotate(a, contrast), annotate(b, contrast)


def _trajectory(rng, heldout, target, length):
    """Vary observation loss, interruptions, deliberate errors and retries."""
    decoy = rng.choice([d for d in DEVICES if d != target])
    charged = rng.random() < 0.5
    w = World((target,) if charged else ())
    resource = ("ready" if charged else "empty") if rng.random() < 0.57 else "none"
    feeling = _feeling(rng, target, heldout)
    rows = [Sensor("goal", target, resource=resource), feeling]
    if rng.random() < 0.5:
        rows.reverse()
    if rng.random() < 0.3:
        rows += w.perform("inspect", target)
    if rng.random() < 0.45:
        rows.append(Sensor("review"))
    if not charged and rng.random() < 0.28:
        rows += w.perform("refill", target)
    actor = rng.choice(("self", "self", "other"))
    attempt, receipt = w.perform("start", target, actor=actor)
    visible = rng.random()
    if visible < 0.85:
        rows.append(attempt)
    if visible < 0.6 or visible >= 0.85:
        rows.append(receipt)
    if rng.random() < 0.54:
        rows.append(
            Sensor("claim", target, rng.choice(("self", "other")), rng.choice(("ran", "blocked")))
        )
    rows += w.perform("inspect", target)
    if not w.complete(target):
        rows += w.perform("refill", target)
        rows.append(Sensor("review"))
        rows += w.perform("start", target)
        rows += w.perform("inspect", target)
    if rng.random() < 0.19:
        rows.append(Sensor("cancel"))
    out = rows[:2]
    for event in rows[2:]:
        if len(out) >= length:
            break
        if rng.random() < 0.4:
            out.append(_noise(rng, decoy, delay=rng.choice((0, 1, 2, 4, 8))))
        out.append(event)
    while len(out) < length:
        out.append(_noise(rng, decoy, delay=rng.choice((0, 1, 2, 4, 8, 16))))
    return out[:length]


def sample(rng, *, heldout=False, length=16):
    if length < 2:
        raise ValueError("expected at least two observations")
    if length >= 6 and rng.random() < 0.43:
        case = rng.choice(CONTRASTS)
        return annotate(rng.choice(_twins(rng, heldout, length, case)), case)
    first, second = rng.sample(DEVICES, 2)
    if length >= 10 and rng.random() < 0.39:
        pivot = rng.randint(4, length - 4)
        return annotate(
            _trajectory(rng, heldout, first, pivot) + _trajectory(rng, heldout, second, length - pivot),
            "switch",
        )
    return annotate(_trajectory(rng, heldout, first, length), "trajectory")


def batch(rng, size, length=16, *, heldout=False, device="cpu"):
    """Return integer inputs, per-step targets and sources, each batch first."""
    import torch

    if size <= 0:
        raise ValueError("batch must have positive size")
    episodes = [sample(rng, length=length, heldout=heldout) for _ in range(size)]
    return tuple(
        torch.tensor([getattr(e, field) for e in episodes], dtype=torch.long, device=device)
        for field in ("x", "y", "sources")
    )
