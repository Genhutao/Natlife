"""A neural, participant-indexed short-term affect memory for N1.

Each participant is a distribution over feelings with its own dated support.
The third slot remembers whether the user left the floor open for advice.
Transferring a report to a different participant keeps the evidence address.
There is no stored utterance or lexical dispatch at inference time.
"""

from dataclasses import dataclass, field

import torch
from torch import nn
from torch.nn import functional as F

from .dialogue_state import MOODS
from .neural_dialogue import restore
from .social_read import SocialRead
from .stance import INTENTS, OWNERS
from .timeline import batch_text

FEELINGS = (
    "unknown",
    "sad",
    "hurt",
    "angry",
    "nervous",
    "worried",
    "afraid",
    "lonely",
    "happy",
    "relieved",
    "tired",
    "calm",
)
CORE = (
    "neutral",
    "sad",
    "sad",
    "angry",
    "anxious",
    "anxious",
    "anxious",
    "lonely",
    "happy",
    "relieved",
    "neutral",
    "neutral",
)
MODES = ("open", "listen", "silence")
ACTS = (
    "pass",
    "empathize",
    "acknowledge_other",
    "listen",
    "advice",
    "ask_self",
    "ask_other",
    "compare",
    "clarify",
    "silence",
)
REQUESTS = (
    "plain",
    "listen",
    "advice",
    "silence",
    "ask_self",
    "ask_other",
    "compare",
    "switch",
    "fiction",
    "clarify",
    "continue",
    "ack",
)
EDITS = ("keep", "clear", "copy", *FEELINGS[1:])
GATES = ("clear", "retain", "copy", "current")
LABELS = (EDITS, EDITS, REQUESTS)
N = len(FEELINGS)
W = 64
SLOTS = N * 2 + len(MODES)


@dataclass(frozen=True)
class AffectState:
    rows: torch.Tensor
    # A tuple per slot, with one original source and optionally its correction.
    citations: tuple
    stamped: tuple
    day: int
    turn: int


@dataclass(frozen=True)
class AffectDecision:
    action: str
    user: str
    peer: str
    preference: str
    sources: tuple
    confidence: float
    request: str
    change: tuple
    salience: tuple
    words: object = field(repr=False, compare=False, default=None)

    @property
    def active(self):
        return self.action != "pass" and self.confidence >= 0.80

    def metrics(self):
        return dict(
            action=self.action,
            user=self.user,
            peer=self.peer,
            preference=self.preference,
            sources=list(self.sources),
            confidence=round(self.confidence, 5),
            request=self.request,
            active=self.active,
            change=list(self.change),
            salience=[round(r, 4) for r in self.salience],
        )

    def project(self, social):
        """Map retained *new* observations and intent into N1's parallel state update.

        A question about an older feeling does not re-write that feeling as new.
        The numerical social read is compatible with existing stance heads.
        """
        if not self.active:
            return social
        wrote = self.change[0] in ("current", "copy") and self.user != "unknown"
        course = CORE[FEELINGS.index(self.user)] if wrote else "neutral"
        owner = "self" if wrote else "other" if self.change[1] in ("current", "copy") else "unknown"
        intent = self.action if self.action in ("listen", "advice", "silence") else "plain"

        def one(labels, k):
            return F.one_hot(torch.tensor([labels.index(k)]), len(labels)).float()

        proposed = SocialRead(one(MOODS, course), one(INTENTS, intent), one(OWNERS, owner))
        if social is None:
            return proposed
        # The state model only identifies a subset of the stance model's speech
        # acts. Preserve the other intention mass and its corresponding view.
        shared = torch.tensor(
            [key in ("plain", "listen", "advice", "silence") for key in INTENTS],
            device=social.request.device,
        )
        remaining = social.request.masked_fill(shared[None], 0)
        compatible = (1 - remaining.sum(-1, keepdim=True)).clamp(0, 1)
        request = (
            social.request
            if intent == "plain"
            else remaining + compatible * proposed.request.to(social.request)
        )
        # A request without an affect report provides no evidence against an
        # independently recognized mood. Recalled emotions stay read-only.
        if owner == "unknown" and intent != "plain":
            return SocialRead(social.feeling, request, social.owner)
        feeling = torch.lerp(social.feeling, proposed.feeling.to(social.feeling), compatible)
        owner_prob = torch.lerp(social.owner, proposed.owner.to(social.owner), compatible)
        return SocialRead(feeling, request, owner_prob)

    @torch.inference_mode()
    def realize(self, variant=0):
        """Return a grounded neural surface or empty string for pass/low confidence."""
        if not self.active or self.words is None:
            return ""
        user = self.user if self.salience[0] >= 0.5 else "unknown"
        peer = self.peer if self.salience[1] >= 0.5 else "unknown"
        return self.words.speak(self.action, user, peer, variant)


class Block(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(W)
        self.conv = nn.Conv1d(W, W * 2, 3, dilation=dilation, padding=dilation)

    def forward(self, x, live):
        z = self.conv((self.norm(x) * live).transpose(1, 2)).transpose(1, 2)
        return (x + F.glu(z, -1)) * live


class AffectiveMemory(nn.Module):
    def __init__(self):
        super().__init__()
        self.empty_age = 1.67
        self.tok = nn.Embedding(22024, W, padding_idx=0)
        self.norm = nn.LayerNorm(W)
        self.stages = nn.ModuleList(Block(d) for d in (1, 2, 4, 1))
        self.att = nn.Linear(W, 8)
        self.reduce = nn.Sequential(
            nn.Linear(8 * W, 240), nn.SiLU(), nn.LayerNorm(240), nn.Dropout(0.08)
        )
        self.learn = nn.ModuleList(nn.Linear(240, len(y)) for y in LABELS)
        self.revise = nn.Sequential(
            nn.Linear(sum(map(len, LABELS)) + SLOTS + 4, 144),
            nn.SiLU(),
            nn.Linear(144, 3 * len(GATES) + len(MODES)),
        )
        self.act = nn.Sequential(
            nn.Linear(sum(map(len, LABELS)) + SLOTS + len(GATES) * 3, 160),
            nn.SiLU(),
            nn.Linear(160, 96),
            nn.SiLU(),
            nn.Linear(96, len(ACTS) + 3),
        )
        self.words = None

    @classmethod
    def warm(cls):
        net = cls()
        parent = restore("n1_polarity")["model"]
        with torch.no_grad():
            net.tok.weight.copy_(parent["tok_emb.weight"])
        return net

    @classmethod
    def load(cls, name="n1_affective", *, voice=True):
        ck = restore(name)
        if ck["labels"] != (LABELS, FEELINGS, ACTS, GATES, MODES):
            raise ValueError("incompatible memory labels")
        model = cls()
        model.load_state_dict(ck["model"])
        model.empty_age = ck.get("empty_age", 1.67)
        if voice:
            from .affective_voice import AffectiveVoice

            model.words = AffectiveVoice.load()
        return model.eval()

    def encode(self, ids):
        live = (ids > 0).unsqueeze(-1)
        x = self.norm(self.tok(ids)) * live
        for layer in self.stages:
            x = layer(x, live)
        att = self.att(x).masked_fill(~live, -1e4).transpose(1, 2).softmax(-1)
        pooled = self.reduce((att @ x).flatten(1))
        return tuple(h(pooled) for h in self.learn)

    def transition(self, events, state, elapsed):
        """Differentiable read-modify-write with soft address and provenance gates."""
        user, peer, mode = state.split((N, N, len(MODES)), 1)
        evidence = torch.cat(events, 1)
        z = self.revise(torch.cat([evidence, state, elapsed], 1))
        gates = z[:, :12].view(-1, 3, 4)
        allowed = gates.new_tensor([[[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 0, 1]]], dtype=torch.bool)
        gates = gates.masked_fill(~allowed, -1e4)
        moves = gates.softmax(-1)

        def update(i, own, other):
            blank = torch.zeros_like(own)
            blank[:, 0] = 1
            mass = events[i][:, 3:]
            write = F.pad(mass, (1, 0)) + blank * (1 - mass.sum(-1, keepdim=True)).clamp_min(0)
            return (moves[:, i : i + 1, :] @ torch.stack([blank, own, other, write], 1)).squeeze(1)

        empty = torch.zeros_like(mode)
        empty[:, 0] = 1
        next_mode = (
            moves[:, 2, 0:1] * empty + moves[:, 2, 1:2] * mode + moves[:, 2, 3:4] * z[:, 12:].softmax(1)
        )
        rows = torch.cat([update(0, user, peer), update(1, peer, user), next_mode], 1)
        output = self.act(torch.cat([evidence, rows, moves.flatten(1)], 1))
        return rows, gates, output[:, : len(ACTS)], output[:, len(ACTS) :]

    @torch.inference_mode()
    def step(self, state, text, turn, day, *, ablate=""):
        if turn < 1 or not isinstance(day, int):
            raise ValueError("expect positive turns and ordinal day")
        if state is not None and (turn <= state.turn or day < state.day):
            raise ValueError("stale affect branch")
        if ablate == "history":
            state = None
        if state is None:
            prior = torch.zeros(1, SLOTS)
            prior[:, [0, N, 2 * N]] = 1
            before = ((), (), ())
            stamps = (0, 0, 0)
        else:
            prior = state.rows
            before = state.citations
            stamps = state.stamped
        elapsed = torch.tensor(
            [
                [
                    *(min(10, turn - k) / 6 if k else self.empty_age for k in stamps),
                    float(bool(state and day != state.day)),
                ]
            ]
        )
        ids = batch_text([text])[0]
        if ids.shape[-1] > 96:
            raise ValueError("input exceeds local attention width")
        logits = self.encode(ids)
        events = [x.softmax(-1) for x in logits]
        if ablate == "speaker":
            events[0], events[1] = events[1], events[0]
        if ablate == "preference":
            prior = prior.clone()
            prior[:, 2 * N :] = prior.new_tensor([1, 0, 0])
            before = (*before[:2], ())
        if ablate == "time":
            elapsed.zero_()
        rows, gates, actions, refs = self.transition(events, prior, elapsed)
        dist = actions.softmax(-1)
        action = ACTS[int(dist.argmax())]
        updated = tuple(GATES[int(q)] for q in gates[0].argmax(-1))
        tags = (FEELINGS, FEELINGS, MODES)
        values = rows.split((N, N, len(MODES)), 1)
        labels = tuple(names[int(row.argmax())] for names, row in zip(tags, values, strict=True))
        citation = []
        updated_at = []
        for j, g in enumerate(updated):
            if g == "retain":
                src, at = before[j], stamps[j]
            elif g == "current":
                src, at = (turn,), turn
            elif g == "copy":
                src, at = (*before[1 - j][-5:], turn), turn
            else:
                src, at = (), 0
            if labels[j] == tags[j][0]:
                src, at = (), 0
            citation.append(src)
            updated_at.append(at)
        salience = tuple(refs[0].sigmoid().tolist())
        chosen = [j for j, k in enumerate(salience) if k >= 0.5]
        support = tuple(dict.fromkeys(v for j in chosen for v in citation[j]))
        conf = min([float(dist.max()), *(float(values[j].max()) for j in chosen)])
        memory = AffectState(rows, tuple(citation), tuple(updated_at), day, turn)
        result = AffectDecision(
            action,
            *labels,
            support,
            conf,
            REQUESTS[int(events[-1].argmax())],
            updated,
            salience,
            self.words,
        )
        return memory, result
