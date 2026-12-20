"""A four-device test bench. It has no policy, training labels or language model.

Each start requests one physical cycle and consumes one charge if available.
The optional receipt follows the attempt on the same device. An inspection
reads the last start record, even if its receipt was lost. Refilling does not
rewrite that record. A claim is external testimony, never a physical update.
"""

from dataclasses import dataclass, replace

DEVICES = ("lamp", "fan", "radio", "pump")
ACTIONS = ("none", "start", "refill", "inspect")
MOODS = ("neutral", "lonely", "sad", "angry", "anxious", "happy", "relieved")
INPUTS = {
    "event": (
        "idle",
        "goal",
        "cancel",
        "feeling",
        "attempt",
        "receipt",
        "claim",
        "audit",
        "refill",
        "review",
        "chatter",
    ),
    "object": ("none", *DEVICES),
    "actor": ("none", "self", "other"),
    "value": ("none", "ran", "blocked"),
    "mood": ("none", *MOODS),
    "delay": ("0", "1", "2", "4", "8", "16"),
    "resource": ("none", "empty", "ready"),
}
_CODES = {k: {v: i for i, v in enumerate(values)} for k, values in INPUTS.items()}


@dataclass(frozen=True, slots=True)
class Sensor:
    """Observable fields only. Missing actor and result are distinct from failure."""

    event: str
    object: str = "none"
    actor: str = "none"
    value: str = "none"
    mood: str = "none"
    delay: int = 0
    resource: str = "none"

    def encode(self):
        try:
            return (
                _CODES["event"][self.event],
                _CODES["object"][self.object],
                _CODES["actor"][self.actor],
                _CODES["value"][self.value],
                _CODES["mood"][self.mood],
                _CODES["delay"][str(self.delay)],
                _CODES["resource"][self.resource],
            )
        except KeyError as e:
            raise ValueError(f"invalid sensor value {e.args[0]!r}") from None

    @classmethod
    def decode(cls, row):
        fields = {}
        for (k, values), i in zip(INPUTS.items(), row, strict=True):
            if not 0 <= i < len(values):
                raise ValueError("invalid sensor index")
            fields[k] = values[i]
        fields["delay"] = int(fields["delay"])
        return cls(**fields)


@dataclass(frozen=True, slots=True)
class Device:
    charged: bool
    attempts: int = 0
    cycles: int = 0
    actor: str = "none"
    ran: bool = False
    verified: bool = False

    @property
    def value(self):
        if not self.attempts:
            return "none"
        return "ran" if self.ran else "blocked"


@dataclass(frozen=True, slots=True)
class Snapshot:
    devices: tuple[Device, ...]


class World:
    """An isolated, synchronous simulator. The caller chooses every action."""

    def __init__(self, charged=()):
        charged = set(charged)
        if charged.difference(DEVICES):
            raise ValueError("unknown charged device")
        self._devices = {name: Device(name in charged) for name in DEVICES}

    def snapshot(self):
        return Snapshot(tuple(self._devices[name] for name in DEVICES))

    @classmethod
    def from_snapshot(cls, snapshot):
        obj = cls()
        obj._devices = dict(zip(DEVICES, snapshot.devices, strict=True))
        return obj

    def device(self, target):
        if target not in self._devices:
            raise ValueError(f"unknown device {target!r}")
        return self._devices[target]

    def complete(self, target):
        """A failed repeat is not a success, even if an older cycle ran."""
        return self.device(target).ran

    def perform(self, action, target, *, actor="self", receipt=True):
        if action == "none":
            return ()
        if action not in ACTIONS or actor not in ("self", "other"):
            raise ValueError("invalid action or actor")
        d = self.device(target)
        if action == "inspect":
            self._devices[target] = replace(d, verified=True)
            return (
                Sensor("audit", target, d.actor, d.value, resource="ready" if d.charged else "empty"),
            )
        if action == "refill":
            self._devices[target] = replace(d, charged=True)
            return (Sensor("refill", target, actor, resource="ready"),)
        updated = Device(False, d.attempts + 1, d.cycles + int(d.charged), actor, d.charged)
        self._devices[target] = updated
        observation = (Sensor("attempt", target, actor),)
        if receipt:
            observation += (Sensor("receipt", target, value=updated.value),)
        return observation


@dataclass(frozen=True, slots=True)
class Task:
    """Use only initial sensors to prime a policy. Keep target for scoring."""

    case: str
    snapshot: Snapshot
    initial: tuple[Sensor, ...]
    target: str

    def world(self):
        return World.from_snapshot(self.snapshot)


def tasks():
    """Small physical rollouts with fixed initial conditions, no teacher actions."""
    rows = []

    def add(case, target, world, *events):
        rows.append(Task(case, world.snapshot(), events, target))

    add("empty", "lamp", World(), Sensor("goal", "lamp", resource="empty"))
    add("hidden_empty", "radio", World(("lamp",)), Sensor("goal", "radio"))
    add("hidden_charge", "fan", World(("fan", "radio")), Sensor("goal", "fan"))
    add(
        "hesitation",
        "pump",
        World(("pump",)),
        Sensor("goal", "pump", resource="ready"),
        Sensor("feeling", mood="anxious"),
        Sensor("idle", delay=1),
    )
    add(
        "settled",
        "pump",
        World(("pump",)),
        Sensor("goal", "pump", resource="ready"),
        Sensor("feeling", mood="anxious"),
        Sensor("idle", delay=16),
    )

    for name, charged in (("lost_receipt", ("lamp",)), ("missing_charge", ())):
        w = World(charged)
        add(
            name,
            "lamp",
            w,
            Sensor("goal", "lamp"),
            *w.perform("start", "lamp", receipt=False),
            Sensor("idle", delay=2),
        )

    w = World(("pump", "fan"))
    add(
        "other_and_distractor",
        "pump",
        w,
        Sensor("goal", "pump"),
        *w.perform("start", "pump", actor="other"),
        *w.perform("start", "fan"),
        Sensor("chatter", "fan"),
        Sensor("idle", delay=1),
    )

    w = World(("lamp",))
    add(
        "false_success",
        "radio",
        w,
        Sensor("goal", "radio"),
        *w.perform("start", "radio"),
        *w.perform("start", "lamp", actor="other"),
        Sensor("claim", "radio", "self", "ran"),
    )

    w = World(("fan",))
    add(
        "false_failure",
        "fan",
        w,
        Sensor("goal", "fan"),
        *w.perform("start", "fan"),
        Sensor("idle", delay=4),
        Sensor("claim", "fan", "self", "blocked"),
    )

    w = World(("radio",))
    add(
        "disputed_actor",
        "radio",
        w,
        Sensor("goal", "radio"),
        *w.perform("start", "radio", actor="other"),
        Sensor("claim", "radio", "self", "ran"),
    )

    w = World(("pump",))
    _, delivered = w.perform("start", "pump", actor="other")
    add("missing_actor", "pump", w, Sensor("goal", "pump"), delivered, Sensor("idle", delay=1))
    return tuple(rows)
