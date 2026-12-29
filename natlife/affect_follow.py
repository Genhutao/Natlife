"""Read an elliptical response only against a delivered, attributed affect turn."""

from dataclasses import dataclass
from unicodedata import normalize

import torch
from torch import nn
from torch.nn import functional as F

from .affective_memory import FEELINGS, N
from .neural_dialogue import restore
from .role_goal_plan import VARIANTS
from .timeline import batch_text
from .word_inquiry_session import channels
from .word_sharing import SLOT
from .word_use_session import Proposal

NAME = "n1_affect_follow_c"
MOVES = ("pass", "doubt", "readback", "repair", "comfort", "listen", "advice", "switch")
REPORTS = ("statement", "question", "quotation")
FORMAT = (MOVES, REPORTS, 1)
LIMIT = 86


def batch(rows):
    n = max(map(len, rows))
    return torch.tensor(
        [
            [1 + ord(normalize("NFKC", ch)[0]) % 4096 for ch in text] + [0] * (n - len(text))
            for text in rows
        ]
    )


@dataclass(frozen=True)
class Choice:
    move: str
    score: float
    span: tuple = ()


@dataclass(frozen=True)
class Trace:
    day: int
    turn: int
    at: float
    origin: int
    question: tuple


class Reader(nn.Module):
    """Two projections share a character encoder. A source question is an exact span."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(4097, 36, padding_idx=0)
        self.local = nn.ModuleList(nn.Conv1d(36, 36, 3, dilation=d, padding=d) for d in (1, 1, 2, 4, 2))
        self.address = nn.Linear(36, 2)
        self.attention = nn.Linear(36, 4)
        self.reduce = nn.Sequential(nn.Linear(36 * 5, 96), nn.SiLU(), nn.LayerNorm(96))
        self.follow = nn.Linear(96, len(MOVES))
        self.speech = nn.Linear(96, len(REPORTS))

    @classmethod
    def load(cls, name=NAME):
        ck = restore(name)
        if ck["format"] != FORMAT:
            raise ValueError("unrecognized affect follow-up checkpoint")
        model = cls()
        model.load_state_dict(ck["model"])
        if "verification" in ck:
            verifier = cls()
            verifier.load_state_dict(ck["verification"])
            model.verifier = verifier
        return model.eval()

    def forward(self, ids):
        valid = ids.ne(0).unsqueeze(-1)
        letters = self.embedding(ids)
        x = letters
        for layer in self.local:
            z = F.silu(layer(x.transpose(1, 2)).transpose(1, 2))
            x = (x + F.dropout(z, 0.065, self.training)) * valid
        attention = self.attention(x).masked_fill(~valid, -1e4).transpose(1, 2).softmax(-1)
        avg = letters.sum(1) / valid.sum(1).clamp_min(1)
        h = self.reduce(torch.cat(((attention @ x).flatten(1), avg), 1))
        return self.follow(h), self.speech(h), self.address(x).masked_fill(~valid, -1e4)

    @torch.inference_mode()
    def read(self, text, *, source=False):
        if not 0 < len(text) <= LIMIT:
            return Choice("pass", 0.0)
        primary = self._score(text, source)
        verifier = getattr(self, "verifier", None)
        if verifier is None:
            return primary
        other = verifier._score(text, source)
        if primary.move != other.move or min(primary.score, other.score) < 0.80:
            return Choice("pass", 0.0)
        # A source address also needs both endpoint pairs to agree. Do not
        # calculate a higher score by assuming the two encoders are independent.
        if primary.span != other.span:
            return Choice(primary.move, max(primary.score, other.score))
        return max((primary, other), key=lambda cue: cue.score)

    def _score(self, text, source):
        out, kind, bounds = self(batch([text]))
        score, index = (kind if source else out)[0].softmax(-1).max(0)
        move = (REPORTS if source else MOVES)[int(index)]
        if move != "question":
            return Choice(move, float(score))
        support, best = bounds[0].softmax(0).max(0)
        a, b = best.tolist()
        span = tuple(map(ord, text[a : b + 1])) if a <= b and float(support.min()) >= 0.85 else ()
        return Choice(move, float(score), span)


def accept(c, out, day, now):
    """Only a just-delivered clarification may retain the exact earlier question for one turn."""
    w = getattr(c, "witness", None)
    op = out.get("operation") or {}
    if (
        not isinstance(w, Trace)
        or not w.question
        or w.day != day
        or w.turn != c.turn
        or w.origin != c.turn - 1
        or not 0 <= now - w.at < 120
        or c.active_role != "none"
        or out.get("corrected")
        or out.get("tick")
        or not out.get("ended")
        or not out.get("text")
        or not out.get("outgoing")
        or out.get("style") != "word_use"
        or op.get("intent") != "affect_follow"
        or op.get("move") != "doubt"
        or op.get("origin") != w.origin
    ):
        return
    return w


def prior(c, day, now):
    f = getattr(c, "live_flow", None)
    if (
        not f
        or f.sends
        or c.active_role != "none"
        or f.context.role != "none"
        or f.context.day != day
        or f.context.turn != c.turn
        or not 0 <= now - f.said < 120
        or not 0 <= now - f.heard < 120
        or getattr(f.context, "delivery", "empty") != "statement"
        or getattr(c, "floor_action", "pass") not in ("pass", "single")
        or getattr(c, "suspended", None)
        or getattr(c, "delayed", None)
        or getattr(c, "simulation", None) is not None
        or getattr(c, "description_state", None)
        or not getattr(c, "tape", None)
        or c.tape.mode
    ):
        return
    x, y, autonomous = channels(c, day, now)
    if not x or not y or autonomous:
        return
    if getattr(f, "notions", ()) and f.notions[-1].turn == c.turn and f.notions[-1].revoked:
        return
    return f.context, "".join(map(chr, y))


def affect(c, ctx, day):
    # Only a new first-person affect source may anchor an unqualified reaction.
    mood = ctx.mood
    trace = getattr(c, "affect_trace", None)
    feeling = "unknown"
    if trace is not None and trace.day == day and trace.turn == c.turn:
        if trace.stamped[1] == c.turn and trace.stamped[0] != c.turn:
            return
        if trace.stamped[0] == c.turn and c.turn in trace.citations[0]:
            score, label = trace.rows[0, :N].max(0)
            if float(score) >= 0.84:
                feeling = FEELINGS[int(label)]
    if c.turn not in ctx.refs:
        return
    if mood in ("sad", "angry", "anxious", "lonely"):
        return "concern", feeling
    if mood in ("happy", "relieved"):
        return "cheer", feeling


def answer(c, move, angle, origin, score, line, refs, explanation, witness=None):
    if not line:
        return
    return Proposal(
        line,
        tuple(dict.fromkeys((*refs, origin, c.turn + 1))),
        dict(
            event="word_use",
            intent="affect_follow",
            move=move,
            angle=angle,
            origin=origin,
            confidence=round(score, 6),
            performed=False,
            explanation=explanation,
        ),
        witness=witness,
    )


@torch.inference_mode()
def propose(c, text, day, variant, now):
    net = getattr(c.system, "affect_follow", None)
    current = prior(c, day, now)
    if not net or not current or not text:
        return
    ctx, spoken = current
    history = getattr(c, "affect_follow_trace", None)
    earlier = bool(
        isinstance(history, Trace)
        and history.day == day
        and history.turn == c.turn
        and history.origin == c.turn - 1
        and 0 <= now - history.at < 120
    )
    state = affect(c, ctx, day)
    if not state and not earlier:
        return
    cue = net.read(text)
    if cue.score >= 0.94 and cue.move == "readback" and earlier:
        return recall(c, history.question, history.origin, cue.score, (history.origin, c.turn), 0)
    if not state or cue.move not in ("doubt", "readback", "repair", "comfort"):
        return
    tone, feeling = state
    listener = getattr(c.system, "turn_link", None)
    if cue.score < 0.94 and cue.score >= 0.8 and cue.move == "doubt" and listener:
        backup = listener.read(text, (tone, "none", "none", "none"))
        if backup and backup[0] == ("comfort" if tone == "concern" else "surprise"):
            cue = Choice(cue.move, backup[2])
    if cue.score < 0.94:
        return
    memory = getattr(c.system, "affective", None)
    if memory is not None:
        if batch_text([text])[0].shape[-1] > 96:
            return
        # An explicit new self- or peer-report takes precedence over an
        # elliptical reading. This counterfactual check never commits state.
        _, update = memory.step(None, text, c.turn + 1, day)
        if any(op in ("current", "copy") for op in update.change[:2]) or update.request in (
            "silence",
            "listen",
            "advice",
            "switch",
            "fiction",
        ):
            return
    source = net.read(spoken, source=True)
    # An explicit comfort request remains grounded by prior() and the
    # delivered affect trace even when the previous empathic wording was a
    # statement rather than a question. Readback and repair still require
    # a clearly addressed earlier question.
    comfort_request = cue.move == "comfort"
    if comfort_request:
        if cue.score < 0.94:
            return
    elif source.score < 0.94 or source.move not in ("question", "statement"):
        return
    question = (
        source.span
        if source.score >= 0.94 and source.move == "question"
        else ()
    )
    if cue.move == "readback":
        return recall(c, question, c.turn, cue.score, ctx.refs, variant)
    v = VARIANTS[variant % len(VARIANTS)]
    score = min(cue.score, source.score)
    if cue.move == "repair":
        listener = getattr(c.system, "reception", None)
        if not listener:
            return
        line = listener.speaker.spell(("repair", "plain", v))
        return answer(
            c, cue.move, "repair", c.turn, score, line, ctx.refs, "你在纠正我刚才对你感受的理解。"
        )
    if cue.move == "comfort":
        voice = getattr(getattr(memory, "base", memory), "words", None)
        if not voice or tone != "concern":
            return
        line = (
            voice.speak("empathize", feeling, "unknown", variant)
            if feeling != "unknown"
            else voice.speak("listen", "unknown", "unknown", 0)
        )
        if not line or line == spoken:
            line = voice.speak("listen", "unknown", "unknown", 0)
        return answer(
            c,
            cue.move,
            "empathize",
            c.turn,
            score,
            line,
            ctx.refs,
            "你想得到一点陪伴，我沿用你刚刚表达的感受。",
        )
    if not listener:
        return
    # Ordinary replies and unsolicited additions are different speech sources.
    # For an ordinary response the selected voice cannot claim another send.
    effect, style = ("comfort", 0) if tone == "concern" else ("surprise", 1)
    line = listener.voice.spell((effect, "plain", VARIANTS[style]))
    if line == spoken:
        return
    trace = Trace(day, c.turn + 1, now, c.turn, question) if question else None
    return answer(
        c,
        cue.move,
        effect,
        c.turn,
        score,
        line,
        ctx.refs,
        "这是对刚才那句情绪回应的疑问，没有改写你的感受。",
        trace,
    )


def recall(c, question, origin, score, refs, variant):
    voice = getattr(getattr(c.system, "inquiry", None), "voice", None)
    if not question or not voice:
        return
    line = voice.spell(("said_host", "plain", VARIANTS[variant % len(VARIANTS)]))
    if not line or line.count(SLOT) != 1:
        return
    uttered = "".join(map(chr, question))
    return answer(
        c,
        "readback",
        "said_host",
        origin,
        score,
        line.replace(SLOT, uttered),
        refs,
        "只回读刚才实际发出的问题，不把追问当成新的情绪报告。",
    )
