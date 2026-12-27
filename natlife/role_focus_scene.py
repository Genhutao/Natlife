"""Temporary stage evidence for identity, objects and participants.

An accepted role owns one short scene. Questions may read its arguments
but never become new observations. There is no user preference write.
"""

from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.nn import functional as F

from .role_entry import MAX_TURN
from .role_focus_amount import Amount, qualify
from .role_focus_frame import StageMention, delivered
from .verbatim import encode
from .word_sharing import SLOT
from .word_use_session import Proposal

MOVES = (
    "pass",
    "object",
    "requested",
    "role",
    "recipient",
    "decliner",
    "contrast",
    "resize",
    "place",
    "action",
    "quantity",
)
POV = ("none", "copy", "你", "我")
FIELDS = ("recipient", "decliner", "predicate", "size", "unit")
SIZES = ("none", "small", "large")
SCENE_SCHEMA = (MOVES, POV, FIELDS, SIZES, 1)


@dataclass(frozen=True)
class Read:
    move: str
    score: float
    fields: dict
    size: str = "none"


@dataclass(frozen=True)
class Stage:
    day: int
    root: int
    at: float
    frame: object
    requested: int = 0
    recipient: str = ""
    decliner: str = ""
    party_turn: int = 0
    quantity: str = ""
    quantity_turn: int = 0

    def live(self, c, day, now):
        return (
            self.day == day
            and self.frame.kind == c.active_role
            and c._origin("actor") == self.root
            and 0 <= c.turn - self.root < 9
            and 0 <= now - self.at < 210
        )


@dataclass(frozen=True)
class Parties:
    positive: str
    negative: str


class SceneReader(nn.Module):
    """Classify the question and mark each argument, including its point of view."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(8193, 40, padding_idx=0)
        self.local = nn.ModuleList(nn.Conv1d(40, 40, 3, padding=d, dilation=d) for d in (1, 1, 2, 4, 2))
        self.drop = nn.Dropout(0.055)
        self.attention = nn.Linear(40, 4)
        self.summary = nn.Sequential(nn.Linear(160, 96), nn.SiLU(), nn.LayerNorm(96))
        self.tags = nn.Linear(40, len(FIELDS) + 1)
        self.decision = nn.Linear(96, len(MOVES) + len(SIZES))
        self.perspective = nn.Linear(40, len(POV))

    def forward(self, ids):
        valid = ids.ne(0).unsqueeze(-1)
        x = self.embed(torch.where(ids.ne(0), 1 + ids % 8192, 0))
        for layer in self.local:
            x = (x + self.drop(F.silu(layer(x.transpose(1, 2)).transpose(1, 2)))) * valid
        p = self.attention(x).masked_fill(~valid, -1e4).transpose(1, 2).softmax(-1)
        h = self.summary((p @ x).flatten(1))
        move, size = self.decision(h).split((len(MOVES), len(SIZES)), -1)
        return move, size, self.tags(x), self.perspective(x)

    @torch.inference_mode()
    def scan(self, text):
        if not text or not 0 < len(text) <= MAX_TURN:
            return Read("pass", 0.0, {})
        kind, size, tags, pov = self(encode([text]))
        score, choice = kind[0].softmax(-1).max(0)
        move = MOVES[int(choice)]
        if move not in ("contrast", "resize"):
            return Read(move, float(score), {})
        roles = tags[0].softmax(-1)
        projected = pov[0].softmax(-1)
        fields = {}
        for i, key in enumerate(FIELDS, 1):
            offsets = (roles.argmax(-1) == i).nonzero().flatten().tolist()
            if not offsets or offsets[-1] - offsets[0] + 1 != len(offsets):
                continue
            a, b = offsets[0], offsets[-1] + 1
            word = text[a:b]
            if not word.isalnum() or len(word) > 12:
                continue
            if key in ("recipient", "decliner"):
                support, side = projected[a:b].mean(0).max(0)
                if float(support) < 0.85 or int(side) == 0:
                    continue
                if POV[int(side)] != "copy":
                    word = POV[int(side)]
            fields[key] = word
        strength, label = size[0].softmax(-1).max(0)
        return Read(move, float(score), fields, SIZES[int(label)] if float(strength) > 0.9 else "none")


SCOPES = ("defer", "object", "role", "history", "decline", "quoted")
SCOPE_SCHEMA = (SCOPES, 1)


class ScopeReader(nn.Module):
    """A separate vote on quotations, refusals and questions about prior actions."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(4097, 32, padding_idx=0)
        self.blocks = nn.ModuleList(nn.Conv1d(32, 32, 3, dilation=d, padding=d) for d in (1, 1, 2, 3, 4))
        self.pool = nn.Linear(32, 4)
        self.choice = nn.Sequential(
            nn.Linear(128, 80), nn.SiLU(), nn.LayerNorm(80), nn.Linear(80, len(SCOPES))
        )

    def forward(self, ids):
        valid = ids.ne(0).unsqueeze(-1)
        x = self.embed(torch.where(ids.ne(0), 1 + ids % 4096, 0))
        for layer in self.blocks:
            y = F.silu(layer(x.transpose(1, 2)).transpose(1, 2))
            x = (x + F.dropout(y, 0.06, self.training)) * valid
        weights = self.pool(x).masked_fill(~valid, -1e4).transpose(1, 2).softmax(-1)
        return self.choice((weights @ x).flatten(1))

    @torch.inference_mode()
    def scan(self, text):
        if not text or len(text) > MAX_TURN:
            return Read("defer", 0.0, {})
        score, idx = self(encode([text]))[0].softmax(-1).max(0)
        return Read(SCOPES[int(idx)], float(score), {})


def accept(reader, c, text, day, out, now):
    stage = getattr(c, "scene_focus", None)
    if out.get("corrected") or c.active_role == "none":
        return
    if stage is not None and not stage.live(c, day, now):
        stage = None
    if not (out.get("ended") and out.get("outgoing") and out.get("text")) or out.get("tick"):
        return stage
    if delivered(c, out):
        frame = reader.focus_frame(text)
        if frame and frame.kind == c.active_role and frame.object.isalnum():
            return Stage(day, c.turn, now, frame)
        return
    if stage is None or out.get("style") != "word_use":
        return stage
    op = out.get("operation") or {}
    if (
        op.get("intent") == "scene_reference"
        and op.get("move") in ("contrast", "decline")
        and op.get("origin") == c.turn
        and op.get("actor_source") == stage.root
        and op.get("scene_only")
        and not op.get("performed")
        and isinstance(getattr(c, "witness", None), Parties)
    ):
        return replace(
            stage, recipient=c.witness.positive, decliner=c.witness.negative, party_turn=c.turn
        )
    if op.get("intent") != "sharing":
        return stage
    if op.get("move") in ("withdraw", "transfer", "revise", "stock", "split", "reported"):
        return
    if op.get("origin") != stage.root or not op.get("scene_only"):
        return stage
    if op.get("move") in ("ask", "give", "decline"):
        # Speech-act labels come from the original sharing transition. The
        # requested item is distinct from who would receive it.
        recipient = {"guest": "你", "host": "我"}.get(op.get("owner"), "")
        if op["move"] == "decline":
            return replace(stage, decliner=recipient, recipient="", party_turn=c.turn)
        return replace(
            stage,
            recipient=recipient,
            decliner="",
            party_turn=c.turn,
            requested=(stage.requested if op.get("revision") else c.turn) if op["move"] == "ask" else 0,
            quantity=op.get("amount", ""),
            quantity_turn=c.turn,
        )
    return stage


def resolve(reader, text):
    cue = reader.address.scan(text)
    if reader.scope is None:
        return cue
    vote = reader.scope.scan(text)
    if vote.score < 0.94 or vote.move == "defer":
        return cue
    if vote.move == "quoted":
        return vote
    # A speaker contrast or quantity correction has its own token evidence.
    if cue.move in ("contrast", "resize") and cue.score >= 0.94:
        return cue
    return vote


def recall_status(c, stage, cue, day, variant, now):
    from .referent_share import Event
    from .referent_share_session import _read, _rows, _sharing_transition, _voice

    q = Event(cue.move, confidence=cue.score)
    rows = _rows(c, day, c.turn, now)
    if rows:
        if (
            len(rows) != 1
            or not isinstance(rows[0].fact, StageMention)
            or not rows[0].active
            or rows[0].sources != (stage.root,)
        ):
            return
        decision = c.system.referent_share.point(q, rows)
        if decision.row:
            reply = _read(c, q, decision, variant, now)
            if reply:
                if cue.move == "decline":
                    return replace(reply, details=dict(reply.details, owner="guest"))
                # This read must not refresh a portion or count as a delivery.
                return replace(reply, witness=None)
    # A refusal needs no evidence that a prop is edible or transferable.
    # Without a separately verified portion there is never an offer or receipt.
    declining = cue.move == "decline"
    if not declining and (stage.decliner != "你" or not stage.party_turn or stage.recipient):
        return
    state = ("incoming", "mentioned" if declining else "declined", "focus")
    effect, _, _, support = _sharing_transition(c.system, q, state)
    if support < 0.8 or effect != ("stop" if declining else "withdrawn"):
        return
    line = c.system.sharing.voice.spell((effect, *_voice(c, variant)))
    if not line or line.count(SLOT) != 1:
        return
    source = c.turn + 1 if declining else stage.party_turn
    refs = tuple(dict.fromkeys((stage.root, source, c.turn + 1)))
    details = dict(
        event="word_use",
        intent="scene_reference",
        move=cue.move,
        origin=source,
        actor_source=stage.root,
        scene_only=True,
        performed=False,
        confidence=round(min(cue.score, support), 6),
        angle=effect,
        explanation="用户拒绝分用场景中的道具。" if declining else "按先前的拒绝核对，未实际给出物品。",
    )
    return Proposal(
        line.replace(SLOT, stage.frame.object),
        refs,
        details,
        witness=Parties("", "你") if declining else None,
    )


def identify(c, stage, cue, variant):
    from .referent_share_session import _voice

    frame = stage.frame
    witness = None
    source = stage.root
    explanations = {
        "role": "核对本场已采纳的扮演身份。",
        "object": "核对角色动作指向的道具。",
        "requested": "核对刚才请求的是哪件道具。",
        "recipient": "按原话核对想要这份东西的人。",
        "decliner": "按原话核对拒绝这份东西的人。",
        "contrast": "分开记录想要和拒绝的两方，未实际递出物品。",
        "place": "核对开场时角色所在的地点。",
        "action": "核对角色在场景中做的动作。",
        "quantity": "回查最近确认的一次份量要求。",
    }
    if cue.move == "contrast":
        yes, no = cue.fields.get("recipient"), cue.fields.get("decliner")
        if not yes or not no or yes == no or not frame.edible:
            return
        value = yes + cue.fields.get("predicate", "")
        witness = Parties(yes, no)
        source = c.turn + 1
    elif cue.move == "requested":
        if not stage.requested:
            return
        value, source = frame.object, stage.requested
    elif cue.move in ("recipient", "decliner"):
        value, source = getattr(stage, cue.move), stage.party_turn
    elif cue.move == "quantity":
        value, source = stage.quantity, stage.quantity_turn
    elif cue.move in ("role", "object", "place", "action"):
        value = getattr(frame, cue.move)
    else:
        return
    if not source or not value:
        return
    if cue.move == "role":
        from .role_goal_plan import VARIANTS

        factors = ("who", False, "none", False, VARIANTS[variant % len(VARIANTS)])
        spelled = c.system.role_entry.lines.spell(factors)
        if not spelled or any(ch in spelled for ch in "TNPA"):
            return
        line = spelled.replace("R", SLOT)
    else:
        line = c.system.sharing.voice.spell(("identify", *_voice(c, variant)))
    if not line or line.count(SLOT) != 1:
        return
    info = {
        "event": "word_use",
        "intent": "scene_reference",
        "move": cue.move,
        "origin": source,
        "actor_source": stage.root,
        "scene_only": True,
        "performed": False,
        "confidence": round(cue.score, 6),
        "explanation": explanations[cue.move],
    }
    refs = tuple(dict.fromkeys([stage.root, source, c.turn + 1]))
    return Proposal(line.replace(SLOT, value), refs, info, witness=witness)


@torch.inference_mode()
def propose(reader, c, text, day, variant, now):
    from .referent_share import Event
    from .referent_share_session import _read, _rows

    stage = getattr(c, "scene_focus", None)
    if (
        not stage
        or not stage.live(c, day, now)
        or not text
        or getattr(c, "suspended", None)
        or getattr(c, "delayed", None)
        or getattr(c, "simulation", None) is not None
        or getattr(c, "floor_action", "pass") not in ("pass", "single")
        or getattr(getattr(c, "tape", None), "mode", 0)
    ):
        return
    cue = resolve(reader, text)
    if cue.score >= 0.94 and cue.move in ("history", "decline"):
        return recall_status(c, stage, cue, day, variant, now)
    if cue.score >= 0.94 and cue.move not in ("pass", "resize"):
        return identify(c, stage, cue, variant)
    if not stage.frame.edible or not getattr(c.system, "referent_share", None):
        return
    rows = _rows(c, day, c.turn, now)
    if (
        len(rows) != 1
        or not isinstance(rows[0].fact, StageMention)
        or not rows[0].active
        or rows[0].sources != (stage.root,)
        or rows[0].last != c.turn
    ):
        return
    row = rows[0]
    if cue.move == "resize" and cue.score >= 0.94 and row.phase == "offered":
        size, unit = cue.fields.get("size"), cue.fields.get("unit")
        if not size or not unit or cue.size == "none" or len(size) + len(unit) > 5:
            return
        amount = Amount(size + unit, cue.size, cue.score, 0, 0)
        q = Event("ask", confidence=cue.score)
        match = c.system.referent_share.point(q, rows)
        if not match.row:
            return
        original = replace(match, row=replace(row, phase="mentioned"))
        base = _read(c, q, original, variant, now)
        if base:
            amendment = replace(base, details=dict(base.details, revision="amount", prior=row.phase))
            return qualify(reader, c, amendment, text, variant, now, amount=amount)
        return
    # An explicit mention, owner or stock edit remains the responsibility of
    # the original reader. A bare amount can use the same scene pointer.
    if row.phase not in ("mentioned", "offered") or getattr(getattr(c, "live_flow", None), "sends", 0):
        return
    q = c.system.referent_share.read(text)
    if q:
        if (
            len(q) != 1
            or q[0].act not in ("ask", "give")
            or q[0].count not in (0, 1)
            or any((q[0].owner, q[0].item, q[0].unit, q[0].reporter, q[0].recipient))
        ):
            return
        request, certainty = reader.frame.query(text, row.phase)
        if request not in (q[0].act, "adjust") or certainty < 0.94:
            return
    return reader.continued_request(c, text, day, variant, now, rows)
