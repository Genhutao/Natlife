"""Joint N1 stage reader. Only acknowledged directions update the session's fictional cast."""

from dataclasses import dataclass, replace

import torch
from torch import nn

from .neural_dialogue import restore
from .role_entry import LABELS, MAX_TURN, Entry, RoleEntry
from .role_goal_plan import VARIANTS, Speller
from .verbatim import encode

FIELDS = ("role", "trait", "alias", "peer", "alternative", "action")
NEW = (
    "cast",
    "swap",
    "previous",
    "who",
    "partner",
    "personality",
    "alias",
    "join",
    "act",
    "company",
    "encourage",
    "assign",
)
EVENTS = LABELS + NEW
TONES = ("none", "plain", "warm", "reserved")
SPEECH = (NEW + ("stay", "exit"), (False, True), TONES, (False, True), VARIANTS)
FORMAT = (EVENTS, FIELDS, SPEECH)
ADAPTER = "n1_role_description"


@dataclass(frozen=True)
class Part:
    role: str
    turn: int
    trait: str = ""
    alias: str = ""
    tone: str = "none"


@dataclass(frozen=True)
class Scene:
    day: int
    at: int
    actor: Part
    peer: Part | None = None
    alternative: Part | None = None
    selection: int = 0

    def valid(self, day, turn):
        return day == self.day and 0 < turn - self.at <= 10


@dataclass(frozen=True)
class Direction:
    text: str
    sources: tuple
    state: Scene | None
    event: str
    confidence: float
    release: bool

    def report(self):
        return dict(
            event="role_prompt",
            intent=self.event,
            confidence=round(self.confidence, 5),
            sources=list(self.sources),
            release=self.release,
            actor_source=self.state.actor.turn if self.state else None,
            selection_source=(self.state.selection or None) if self.state else None,
            peer_source=self.state.peer.turn if self.state and self.state.peer else None,
            alternative_source=(
                self.state.alternative.turn if self.state and self.state.alternative else None
            ),
        )


def advance(previous, event, fields, day, turn):
    """Resolve learned arguments against typed, dated pointers. No lexical tests."""
    if event == "cast" and fields.get("role"):
        actor = Part(
            fields["role"],
            turn,
            fields.get("trait", ""),
            fields.get("alias", ""),
            fields.get("tone", "none"),
        )
        peer = Part(fields["peer"], turn) if fields.get("peer") else None
        other = Part(fields["alternative"], turn) if fields.get("alternative") else None
        return Scene(day, turn, actor, peer, other or (previous.actor if previous else None))
    if previous is None or event == "cast":
        return None
    if event == "previous":
        if not previous.alternative:
            return None
        return Scene(day, turn, previous.alternative, previous.peer, previous.actor, turn)
    if event == "swap":
        if not previous.peer:
            return None
        return Scene(day, turn, previous.peer, previous.actor, previous.alternative, turn)
    if event == "assign":
        if not fields.get("peer"):
            return None
        return replace(previous, at=turn, peer=Part(fields["peer"], turn))
    return replace(previous, at=turn)


def segments(spans):
    """Give each independent argument its own subspan, including on corrections."""
    raw = spans.argmax(0).view(-1, 2).tolist()
    result = {}
    used = set()
    # Resolve only actual collisions. Stronger pointers retain their anchors.
    logits = spans.detach().tolist()

    def margin(i):
        a, b = raw[i]
        j = 2 * i
        return logits[a][j] + logits[b][j + 1] - logits[0][j] - logits[0][j + 1]

    for i in sorted(range(len(raw)), key=margin, reverse=True):
        a, b = raw[i]
        if not (1 <= a <= b):
            continue
        if not used.isdisjoint(range(a, b + 1)):
            j = 2 * i
            best = logits[0][j] + logits[0][j + 1]
            best_start = None
            a = b = 0
            for pos in range(1, len(logits)):
                if pos in used:
                    best_start = None
                    continue
                if best_start is None or logits[pos][j] > logits[best_start][j]:
                    best_start = pos
                score = logits[best_start][j] + logits[pos][j + 1]
                if score > best:
                    a, b, best = best_start, pos, score
            if not a:
                continue
        used.update(range(a, b + 1))
        result[FIELDS[i]] = (a, b)
    return result


class RoleDescription(RoleEntry):
    """Fine-tune the existing stage CNN, adding contextual features and copy pointers."""

    def __init__(self, vocabulary, dictionary, speech):
        super().__init__(vocabulary, dictionary)
        self.classify[-1] = nn.Linear(128, len(EVENTS))
        self.context = nn.Linear(3, 128, bias=False)
        self.span = nn.Linear(64, len(FIELDS) * 2)
        self.manner = nn.Linear(128, len(TONES))
        self.empty = nn.Linear(128, len(FIELDS) * 2)
        self.lines = Speller(SPEECH, *speech)

    @classmethod
    def load(cls, name=ADAPTER):
        data = restore(name)
        if data["schema"] != FORMAT:
            raise ValueError("incompatible N1 role description checkpoint")
        model = cls(data["vocabulary"], data["dictionary"], data["speech"])
        model.load_state_dict(data["model"])
        return model.eval()

    def read(self, ids, context):
        mask = ids.ne(0).unsqueeze(-1)
        valid = mask.float()
        pos = valid.cumsum(1)
        n = valid.sum(1, keepdim=True).clamp_min(1)
        coords = torch.cat((pos / n, 1 - pos / n, pos.eq(1).float(), pos.eq(n).float()), -1)
        x = (self.norm(self.embedding(self.index[ids])) + self.offset(coords)) * valid
        for layer in self.local:
            x = layer(x, valid)
        focus = self.attend(x).masked_fill(~mask, -1e4).transpose(1, 2).softmax(-1)
        pooled = (focus @ x).flatten(1)
        hidden = self.classify[0](pooled) + self.context(context)
        for layer in self.classify[1:-1]:
            hidden = layer(hidden)
        choices = self.classify[-1](hidden)
        addresses = torch.cat(
            (self.empty(hidden).unsqueeze(1), self.span(x).masked_fill(~mask, -1e4)), 1
        )
        return choices, addresses, self.manner(hidden)

    def forward(self, ids):
        return self.read(ids, self.embedding.weight.new_zeros(ids.size(0), 3))[0]

    @torch.inference_mode()
    def parse(self, text, prior=None):
        text = text.strip()
        if not 1 <= len(text) <= MAX_TURN:
            return Entry(), {}
        flags = [[bool(prior), bool(prior and prior.peer), bool(prior and prior.alternative)]]
        logits, spans, manner = self.read(encode([text]), torch.tensor(flags, dtype=torch.float32))
        score, idx = logits.softmax(-1)[0].max(-1)
        event = EVENTS[int(idx)]
        fields = {key: text[a - 1 : b] for key, (a, b) in segments(spans[0]).items()}
        if fields.get("trait"):
            fields["tone"] = TONES[1 + int(manner[0, 1:].argmax())]
        if float(score) < 0.86:
            # A plausible description is unsafe input to the older name writer.
            event = "block" if event == "cast" and fields.get("role") else "pass"
        return Entry(event, float(score)), fields

    def perceive(self, text):
        entry, _ = self.parse(text)
        return entry if entry.kind in LABELS else Entry("block", entry.confidence)

    @torch.inference_mode()
    def scene(self, text, prior, day, turn, variant, active_role="none"):
        if prior and (not prior.valid(day, turn) or active_role != "none"):
            prior = None
        entry, fields = self.parse(text, prior)
        event = entry.kind
        if event in LABELS and not (prior and event in ("exit", "stay")):
            return entry, None
        state = advance(prior, event, fields, day, turn)
        abstain = Entry("block", entry.confidence)
        if not state:
            return abstain, None
        actor, peer = state.actor, state.peer
        slots = dict(
            R=actor.role,
            T=actor.trait,
            N=actor.alias,
            P=peer.role if peer else "",
            A=fields.get("action", ""),
        )
        factors = event, bool(peer), actor.tone, bool(actor.alias), VARIANTS[variant % len(VARIANTS)]
        line = self.lines.spell(factors)
        if not line or any(c in slots and not slots[c] for c in line):
            return abstain, None
        value = "".join(slots.get(c, c) for c in line)
        sources = {turn, actor.turn}
        # A later question depends on both the original role span and its reassignment.
        if state.selection:
            sources.add(state.selection)
        if peer and "P" in line:
            sources.add(peer.turn)
        return abstain, Direction(
            value,
            tuple(sorted(sources)),
            None if event == "exit" else state,
            event,
            entry.confidence,
            active_role != "none",
        )
