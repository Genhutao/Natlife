"""Learn to bind participants and episode roles into reversible, decaying session weights."""

from dataclasses import dataclass
from datetime import date

import torch
from torch import nn
from torch.nn import functional as F

from .dialogue_state import MAX_NAME, MOODS, ROLES, SIGNALS
from .dialogue_voice import VARIANTS, DialogueVoice
from .timeline import decode

# A slot is an address learned during training, not an expression matched against text.
SLOTS = (
    "my_name",
    "your_name",
    "give",
    "hold",
    "gift",
    "lost",
    "destination",
    "rendezvous",
    "food",
    "wait",
    "call",
    "relay",
    "story",
)
BITS = 15
SOURCE = 32
WIDTH = BITS * MAX_NAME + SOURCE + 1
ACTIONS = ("inherit", *SIGNALS)
VOICES = (
    "inherit",
    "scene",
    "hello_peer",
    "forget_peer",
    "forget_alias",
    "unknown_peer",
    "unknown",
    *("ask_" + s for s in SLOTS),
)


@dataclass(frozen=True)
class Moment:
    weights: torch.Tensor
    day: date
    turn: int


@dataclass(frozen=True)
class Proposal:
    signal: str | None
    route: str
    source: int | None
    entity: torch.Tensor
    updated: Moment
    certainty: float


class Recollection(nn.Module):
    """Two heads address a bank, a third makes scoped erasures. A learned routing
    network receives only reading, actor and evidence strength, never the text."""

    def __init__(self, cues):
        super().__init__()
        self.cues = tuple(cues)
        n = len(SLOTS)
        self.project = nn.Sequential(
            nn.Linear(len(cues) + len(ROLES), 100), nn.SiLU(), nn.Linear(100, 80), nn.SiLU()
        )
        self.write = nn.Linear(80, n + 1)
        self.read = nn.Linear(80, n + 1)
        self.reset = nn.Linear(80, n)
        self.delay = nn.Parameter(torch.full((n, 2), -2.0))
        self.fuse = nn.Sequential(nn.Linear(81, 128), nn.SiLU())
        self.action = nn.Linear(128, len(ACTIONS))
        self.voice = nn.Linear(128, len(VOICES))

    def forward(self, cues, roles, evidence):
        z = self.project(torch.cat((cues, roles), -1))
        x = self.fuse(torch.cat((z, evidence), -1))
        return self.write(z), self.read(z), self.reset(z), self.action(x), self.voice(x)

    def decay(self, gaps):
        # elapsed days and unrelated turns, with separate rates for each address
        units = torch.stack((gaps[:, 0], gaps[:, 1] / 64), dim=-1)
        return (-(units @ F.softplus(self.delay).T)).exp()

    def step(self, cues, roles, gaps, old, target, *, ablate=""):
        # The value payload and its source are updated together. A stale branch
        # can be discarded by the web session without leaking a speculative write.
        z = self.project(torch.cat((cues, roles), -1))
        keep = self.decay(gaps) if ablate != "decay" else torch.ones_like(old[:, :, 0])
        if ablate == "memory":
            keep = keep * 0
        if ablate == "role":
            z = self.project(torch.cat((cues, torch.zeros_like(roles)), -1))
        purge = self.reset(z).sigmoid()
        if ablate == "purge":
            purge = purge * 0
        keep = keep * (1 - purge)
        past = old * keep[:, :, None]
        q = self.read(z).softmax(-1)[:, 1:]
        observed = q[:, None, :] @ past
        value = observed[:, 0, :]
        x = self.fuse(torch.cat((z, value[:, -1:]), -1))
        write = self.write(z).softmax(-1)[:, 1:]
        # Delta rule, applied simultaneously across latent addresses.
        new = past + write[:, :, None] * (target[:, None, :] - past)
        return new, value, self.action(x), self.voice(x), q, write, purge

    @torch.inference_mode()
    def propose(self, scene, role, moment, day, turn, *, ablate="", same_message=False):
        if moment is not None and (
            moment.day > day
            or moment.turn > turn
            or (moment.turn == turn and (not same_message or moment.day != day))
        ):
            raise ValueError("out-of-order turn")
        if moment is None:
            moment = Moment(torch.zeros(1, len(SLOTS), WIDTH), day, turn - 1)
        gap = torch.tensor([[(day - moment.day).days, turn - moment.turn]], dtype=torch.float)
        cue = scene.cue if scene.confidence >= 0.70 else "plain"
        observation = F.one_hot(torch.tensor([self.cues.index(cue)]), len(self.cues)).float()
        actor = F.one_hot(torch.tensor([ROLES.index(role)]), len(ROLES)).float()
        goal = encode_payload(scene.entity, turn)
        new, val, intent, voice, q, *_ = self.step(
            observation, actor, gap, moment.weights, goal, ablate=ablate
        )
        hit = Moment(new, day, turn)
        action = ACTIONS[int(intent.argmax())]
        route = VOICES[int(voice.argmax())]
        token, at = decode_payload(val)
        strength = float(val[0, -1])
        if route.startswith("ask_"):
            # A recalled realization must be supported by a valid earlier source.
            if (
                not at
                or at > turn
                or (at == turn and not same_message)
                or not token.any()
                or strength < 0.25
            ):
                return Proposal(None, "inherit", None, scene.entity, hit, strength)
            return Proposal(action, route, at, token, hit, strength)
        return Proposal(
            action if action != "inherit" else None, route, None, scene.entity, hit, strength
        )


def encode_payload(entity, turn):
    if entity.shape != (1, MAX_NAME) or not 0 < turn < 2**SOURCE:
        raise ValueError("invalid payload")
    if not entity.any():
        return torch.zeros(1, WIDTH)
    values = ((entity[:, :, None] >> torch.arange(BITS)) & 1).float().flatten(1)
    tags = ((turn >> torch.arange(SOURCE)) & 1).float()[None]
    return torch.cat((values * 2 - 1, tags * 2 - 1, torch.ones(1, 1)), 1)


def decode_payload(x):
    raw = (x[:, :-1] > 0).long()
    payload, tags = raw.split((BITS * MAX_NAME, SOURCE), dim=-1)
    tokens = (payload.reshape(-1, MAX_NAME, BITS) * (1 << torch.arange(BITS))).sum(-1)
    tag = int((tags * (1 << torch.arange(SOURCE))).sum())
    try:
        s = decode([x for x in tokens[0].tolist() if x >= 8])
    except (ValueError, OverflowError):
        s = ""
    if not s or not ((tokens == 0) | ((tokens >= 8) & (tokens < 22024))).all():
        return torch.zeros_like(tokens), 0
    return tokens, tag


@dataclass
class CastMemory:
    binding: Recollection
    narrator: DialogueVoice
    styles: tuple[str, ...]

    @classmethod
    def load(cls, cues, name="n1_cast_memory"):
        from .neural_dialogue import restore

        m = restore(name)
        a = restore("n1_recall_voice")
        if (
            m["slots"] != SLOTS
            or m["cues"] != cues
            or m["actions"] != ACTIONS
            or m["voices"] != VOICES
            or a["roles"] != ROLES
            or set(a["scenes"]) != set(VOICES[2:])
        ):
            raise ValueError("incompatible cast memory checkpoints")
        binding = Recollection(cues)
        binding.load_state_dict(m["model"])
        narrator = DialogueVoice(a["alphabet"], a["width"], styles=a["scenes"])
        narrator.load_state_dict(a["model"])
        return cls(binding.eval(), narrator.eval(), a["scenes"])

    @torch.inference_mode()
    def speak(self, proposal, role, variant):
        def one(k, n):
            return F.one_hot(torch.tensor([k]), n).float()

        if proposal.route == "copy":
            return decode([x for x in proposal.entity[0].tolist() if x >= 8]), True
        h = self.narrator
        return h.generate(
            one(self.styles.index(proposal.route), len(self.styles)),
            one(ROLES.index(role), len(ROLES)),
            torch.zeros(1, len(MOODS)),
            one(variant, VARIANTS),
            proposal.entity,
            limit=64,
        )[0]
