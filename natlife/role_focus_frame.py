"""Scene-only predicate, argument direction, edible prop and short request heads."""

from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.nn import functional as F

from .referent_share import Event, write
from .role_entry import MAX_TURN
from .verbatim import encode

DIRECTIONS = ("actor", "dependent", "near", "other")
REQUESTS = ("none", "ask", "give", "adjust")
WIDTH = 40
FRAME_SCHEMA = (DIRECTIONS, REQUESTS, WIDTH, 1)


@dataclass(frozen=True)
class Frame:
    role: str
    kind: str
    object: str
    place: str
    action: str
    direction: str
    edible: bool
    confidence: float
    food_score: float
    direction_score: float


@dataclass(frozen=True)
class StageMention(Event):
    """A fictional mention, never a claim about real ownership or consumption."""

    agent: str = ""
    action: str = ""


class FrameHeads(nn.Module):
    """Independent food evidence. Action direction uses the addressed arguments."""

    def __init__(self):
        super().__init__()
        self.letters = nn.Embedding(22024, 24, padding_idx=0)
        self.roles = nn.Embedding(4, 8)
        self.stem = nn.Linear(32, WIDTH)
        self.local = nn.ModuleList(
            nn.Conv1d(WIDTH, WIDTH, 3, padding=d, dilation=d) for d in (1, 1, 2, 4)
        )
        self.attention = nn.Linear(WIDTH, 3)
        self.drop = nn.Dropout(0.08)
        self.predicates = nn.Linear(WIDTH, 2)
        self.meaning = nn.Sequential(nn.Linear(WIDTH * 3, 64), nn.SiLU(), nn.LayerNorm(64))
        self.direction = nn.Linear(64, len(DIRECTIONS))
        self.request = nn.Sequential(nn.Linear(66, 48), nn.SiLU(), nn.Linear(48, len(REQUESTS)))
        self.food = nn.Sequential(nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 2))

    def forward(self, ids, roles, offered):
        word = self.letters(ids)
        valid = ids.ne(0).unsqueeze(-1)
        x = self.stem(torch.cat((word, self.roles(roles)), -1)) * valid
        for conv in self.local:
            x = (x + self.drop(F.silu(conv(x.transpose(1, 2)).transpose(1, 2)))) * valid
        p = self.attention(x).masked_fill(~valid, -1e4).transpose(1, 2).softmax(-1)
        h = self.meaning((p @ x).flatten(1))
        prior = F.one_hot(offered, 2).float() * 4
        dep = roles.eq(2).unsqueeze(-1)
        mean = (word * dep).sum(1) / dep.sum(1).clamp_min(1)
        peak = word.masked_fill(~dep, -1e4).amax(1)
        peak = torch.where(dep.any(1), peak, torch.zeros_like(peak))
        return (
            self.direction(h),
            self.food(torch.cat((mean, peak), -1)),
            self.predicates(x).masked_fill(~valid, -1e4),
            self.request(torch.cat((h, prior), -1)),
        )

    @torch.inference_mode()
    def read(self, text, kind, confidence, fields, offsets):
        roles = torch.zeros(1, len(text), dtype=torch.long)
        for i, slot in enumerate(("role", "object", "place"), 1):
            if slot in offsets:
                a, b = offsets[slot]
                roles[:, a:b] = i
        direction, food, bounds, _ = self(encode([text]), roles, torch.zeros(1, dtype=torch.long))
        strength, label = direction[0].softmax(-1).max(0)
        relation = DIRECTIONS[int(label)]
        a, b = bounds[0].argmax(0).tolist()
        action = text[a : b + 1] if a <= b and not roles[0, a : b + 1].any() else ""
        score = float(food[0].softmax(-1)[1]) if fields.get("object") else 0.0
        return Frame(
            fields["role"],
            kind,
            fields.get("object", ""),
            fields.get("place", ""),
            action,
            relation,
            score >= 0.9,
            confidence,
            score,
            float(strength),
        )

    @torch.inference_mode()
    def query(self, text, phase):
        if not 0 < len(text) <= MAX_TURN or phase not in ("mentioned", "offered"):
            return "none", 0.0
        ids = encode([text])
        pred = self(ids, torch.zeros_like(ids), torch.tensor([int(phase == "offered")]))[-1]
        score, idx = pred[0].softmax(-1).max(0)
        return REQUESTS[int(idx)], float(score)


def delivered(c, out):
    stage = (out.get("stage") or {}).get("kind")
    return (
        stage in ("cat", "knight", "villain")
        and stage == c.active_role == out.get("role")
        and out.get("outgoing")
        and out.get("ended")
        and out.get("text")
        and not out.get("corrected")
        and not out.get("tick")
        and c._origin("actor") == c.turn
    )


def scene_portion(c, out, now):
    from .word_sharing_binding import Portion

    value = getattr(c, "witness", None)
    if (
        isinstance(value, Portion)
        and delivered(c, out)
        and value.origin == value.actor == c.turn
        and value.strength(c.turn, now) >= 0.13
    ):
        return value


def seed(reader, c, text, day, out, now, prior):
    from .referent_share_session import Scene
    from .word_sharing_binding import Portion

    if not delivered(c, out) or not getattr(c.system, "referent_share", None):
        return prior
    frame = reader.focus_frame(text)
    if (
        not frame
        or frame.kind != c.active_role
        or not frame.edible
        or not frame.action
        or frame.direction != "actor"
        or frame.direction_score < 0.87
        or not frame.object.isalnum()
        or len(frame.object) > 14
    ):
        return prior
    source = c.turn
    value = Portion.write(c.system, frame.object, source, now, "mentioned", source)
    if value is None or value.recall(c.system, source, now) != frame.object:
        return prior
    event = StageMention(
        "stock",
        item=frame.object,
        agent=frame.role,
        action=frame.action,
        confidence=min(frame.food_score, frame.confidence, frame.direction_score),
    )
    rows = write(c.system.referent_share, (), event, source, now)
    c.witness = value
    # The accepted scene is the latest witness, not an intervening edit.
    return Scene(day, source, c.active_role, source, (replace(rows[0], last=source),))


def continue_scene(reader, c, text, day, variant, now, rows):
    from .referent_share_session import _read
    from .role_focus_amount import qualify

    scene = getattr(c, "share_trace", None)
    if (
        not scene
        or scene.day != day
        or scene.turn != c.turn
        or c.active_role == "none"
        or c.active_role != scene.role
        or scene.actor != c._origin("actor")
        or len(rows) != 1
        or rows[0] not in scene.rows
        or getattr(c.live_flow, "sends", 0)
    ):
        return
    row = rows[0]
    if (
        not isinstance(row.fact, StageMention)
        or not row.live(c.turn, now)
        or not row.active
        or row.fact.reporter
        or row.sources != (scene.actor,)
        or row.last != c.turn
    ):
        return
    kind, score = reader.frame.query(text, row.phase)
    if kind == "none":
        return
    if score < 0.94:
        # A second independently trained reader must agree on both direction
        # and source before a weak reading can use the dated scene operand.
        vote = c.system.sharing.reader.read(text, ("incoming", row.phase, "focus"))
        if (
            vote
            and vote.act == kind
            and vote.source == "prior"
            and vote.confidence >= 0.94
            and kind in ("ask", "give")
        ):
            score = vote.confidence
        else:
            return
    if kind == "adjust" and row.phase != "offered":
        return
    q = Event("ask" if kind == "adjust" else kind, confidence=score)
    decision = c.system.referent_share.point(q, rows)
    if decision.row is None:
        return
    if kind != "adjust":
        return qualify(reader, c, _read(c, q, decision, variant, now), text, variant, now)
    # A revised quantity amends the pending portion. Recompute the original
    # offer instead of asking the existing transition for another serving.
    original = replace(decision, row=replace(decision.row, phase="mentioned"))
    proposed = _read(c, q, original, variant, now)
    if proposed is None:
        return
    details = dict(proposed.details, prior=row.phase, revision="amount")
    return qualify(reader, c, replace(proposed, details=details), text, variant, now)
