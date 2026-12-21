"""A trainable decision to leave the floor open, think again or speak from an episode."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .cast_memory import SLOTS, decode_payload
from .dialogue_state import MOODS, ROLES
from .dialogue_voice import VARIANTS, DialogueVoice
from .neural_dialogue import restore

TOPICS = ("gift", "hold", "lost", "destination", "rendezvous", "food", "story", "wait")
ACTIONS = ("inherit", "quiet", "consider", *TOPICS)
STYLES = (*TOPICS, "fog_destination", "fog_lost", "rain_rendezvous", "rain_destination")


@dataclass(frozen=True)
class Focus:
    cue: str
    turn: int
    terse: bool
    ticks: int = 0
    sent: bool = False
    state: torch.Tensor | None = None
    variant: int = 0


@dataclass(frozen=True)
class Decision:
    action: str
    probability: float
    word: torch.Tensor | None = None
    source: int | None = None
    style: str | None = None
    narrative_step: bool = False


class Choice(nn.Module):
    """Shared key/query scorer across simultaneous candidate sources."""

    def __init__(self, cues):
        super().__init__()
        self.cues = cues
        self.phrase = nn.Sequential(nn.Linear(72, 52), nn.SiLU(), nn.Linear(52, len(STYLES)))
        self.intent = nn.Embedding(len(cues), 48)
        self.mood = nn.Embedding(len(MOODS), 8)
        self.context = nn.Sequential(nn.Linear(59, 80), nn.SiLU(), nn.Linear(80, 40))
        self.keys = nn.Parameter(torch.randn(len(TOPICS), 24) * 0.12)
        self.match = nn.Sequential(nn.Linear(26, 40), nn.SiLU(), nn.Linear(40, 40))
        self.hold = nn.Sequential(nn.Linear(41, 36), nn.SiLU(), nn.Linear(36, 3))

    def forward(self, cue, mood, state, access):
        h = self.context(torch.cat((self.intent(cue), self.mood(mood), state), -1))
        keys = self.keys[None].expand(cue.shape[0], -1, -1)
        k = self.match(torch.cat((keys, access), -1))
        logits = (h[:, None] * k).sum(-1) / 6.0
        alt = self.hold(torch.cat((h, logits.max(-1, keepdim=True).values), -1))
        texture = self.phrase(
            torch.cat([self.intent(cue)[:, None].expand(-1, len(TOPICS), -1), keys], -1)
        )
        return torch.cat((alt, logits), -1), texture


@dataclass
class Continuation:
    policy: Choice
    voice: DialogueVoice
    styles: tuple[str, ...]

    @classmethod
    def load(cls, binding):
        a = restore("n1_after_voice")
        b = restore("n1_afterthought")
        if (
            a["scenes"] != STYLES
            or b["styles"] != STYLES
            or b["cues"] != binding.cues
            or b["actions"] != ACTIONS
            or a["roles"] != ROLES
            or b["moods"] != MOODS
        ):
            raise ValueError("incompatible afterthought models")
        net = Choice(b["cues"])
        net.load_state_dict(b["model"])
        decoder = DialogueVoice(a["alphabet"], a["width"], styles=STYLES)
        decoder.load_state_dict(a["model"])
        return cls(net.eval(), decoder.eval(), STYLES)

    @torch.inference_mode()
    def consider(self, focus, mood, memory, binding, day, narrative=None):
        evidence = {}
        x = torch.zeros(1, len(TOPICS), 2)
        if memory is not None and memory.day <= day and memory.turn <= focus.turn:
            gaps = torch.tensor(
                [[(day - memory.day).days, focus.turn - memory.turn]], dtype=torch.float32
            )
            weights = memory.weights * binding.decay(gaps)[:, :, None]
            for j, topic in enumerate(TOPICS):
                payload = weights[:, SLOTS.index(topic)]
                strength = float(payload[0, -1])
                if strength < 0.25:
                    continue
                token, turn = decode_payload(payload)
                if not 0 < turn <= focus.turn or not token.any():
                    continue
                evidence[topic] = (token, turn)
                x[0, j] = torch.tensor([strength, 1.0 / (1.0 + focus.turn - turn)])
        logits, texture = self.policy(
            torch.tensor([self.policy.cues.index(focus.cue)]),
            torch.tensor([MOODS.index(mood)]),
            torch.tensor([[float(focus.terse), float(min(2, focus.ticks)), float(focus.sent)]]),
            x,
        )
        # An unsupported anchor cannot become a quotation, even on a misclassification.
        logits[:, 3:] = logits[:, 3:].masked_fill(x[:, :, 0] <= 0, -1e4)
        p, i = logits.softmax(-1).max(-1)
        action = ACTIONS[int(i)]
        style = STYLES[int(texture[0, TOPICS.index(action)].argmax())] if action in evidence else None
        decision = Decision(action, float(p), *evidence.get(action, (None, None)), style)
        if narrative is not None:
            return narrative.choose(focus, mood, decision, evidence)
        return decision, None

    def speak(self, decision, role, variant):
        def one(k, n):
            return F.one_hot(torch.tensor([k]), n).float()

        return self.voice.generate(
            one(self.styles.index(decision.style), len(self.styles)),
            one(ROLES.index(role), len(ROLES)),
            torch.zeros(1, len(MOODS)),
            one(variant, VARIANTS),
            decision.word,
            limit=64,
        )[0]
