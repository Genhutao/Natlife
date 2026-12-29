"""Short-lived changes of feeling, with independent sources for both sides.

Only two current distributions, at most two previous labels and their origins
are carried between events. Explicit names are represented by hashed identity
checks, never inserted into an answer or replayed to the language network.
"""

import unicodedata
from dataclasses import dataclass, field
from hashlib import sha256

import torch

from .affective_delta import BASE, NAME, REQUEST, DeltaReader
from .affective_memory import FEELINGS, AffectDecision, AffectiveMemory, AffectState, N
from .affect_scope import normalize_self_report
from .affective_shift_voice import ShiftVoice
from .neural_dialogue import restore
from .timeline import batch_text


@dataclass(frozen=True)
class Difference:
    earlier: str
    later: str
    origins: tuple
    turn: int


@dataclass(frozen=True)
class Trace(AffectState):
    prior: tuple = (None, None)
    identity: bytes = b""


@dataclass(frozen=True)
class Recollection(AffectDecision):
    expression: str = ""
    old_value: str = "unknown"
    new_value: str = "unknown"
    speaker: object = field(default=None, repr=False, compare=False)

    def realize(self, variant=0):
        if not self.active:
            return ""
        return self.speaker.speak(self.expression, self.old_value, self.new_value, variant)

    def metrics(self):
        return dict(
            super().metrics(),
            interpretation=self.expression,
            previous=self.old_value,
            latest=self.new_value,
        )

    def project(self, social):
        # Reading an emotion or offering the floor is not a new feeling.
        return social


def previous_label(old, slot):
    return FEELINGS[int(old.rows[0, N * slot : N * (slot + 1)].argmax())]


def track(old, new, decision, identity):
    """Retain the preceding value only for a live, identifiable participant."""
    records = [None, None]
    key = b""
    if old is not None and old.day == new.day:
        records = list(getattr(old, "prior", (None, None)))
        key = getattr(old, "identity", b"")
        for slot in range(2):
            sources = new.citations[slot]
            was = old.citations[slot]
            stale = not was or new.turn - old.stamped[slot] >= 6
            different = slot == 1 and (identity is None or (identity and key != identity))
            if (
                stale
                or not sources
                or different
                or (records[slot] and new.turn - records[slot].turn >= 6)
            ):
                records[slot] = None
            if not sources or stale or different or decision.change[slot] not in ("current", "copy"):
                continue
            prev = previous_label(old, slot)
            now = previous_label(new, slot)
            if prev != "unknown" and now != "unknown":
                records[slot] = Difference(prev, now, tuple(dict.fromkeys((*was, *sources))), new.turn)
    if not new.citations[1]:
        key = b""
    elif decision.change[1] in ("copy", "current"):
        if identity:
            key = identity
        elif identity is None or old is None or old.day != new.day or new.turn - old.stamped[1] >= 6:
            key = b""
    return Trace(new.rows, new.citations, new.stamped, new.day, new.turn, tuple(records), key)


def answer(state, relation, identity):
    """Select observations, never manufacture a value for an absent record."""
    blank = ("unknown", "unknown")
    if relation == "invite":
        return "invite", *blank, ()
    if relation.endswith("_peer") and (identity is None or (identity and identity != state.identity)):
        return "unbound", *blank, ()
    if relation in ("present_self", "present_peer"):
        return None
    if relation in ("prior_self", "prior_peer"):
        slot = int(relation == "prior_peer")
        record = state.prior[slot]
        if not record:
            return "unknown", *blank, ()
        return relation, record.earlier, "unknown", record.origins
    if relation != "delta":
        return None
    known = [(i, v) for i, v in enumerate(state.prior) if v is not None]
    if not known:
        return "unknown", *blank, ()
    pivot = max(v.turn for _, v in known)
    current = [(i, v) for i, v in known if v.turn == pivot]
    diff = [(i, v) for i, v in current if v.earlier != v.later]
    sources = tuple(sorted({q for _, v in current for q in v.origins}))
    if not diff:
        return "no_change", *blank, sources
    if len(diff) > 1:
        return "delta_both", *blank, sources
    slot, record = diff[0]
    return ("delta_peer" if slot else "delta_self"), record.earlier, record.later, sources


def signature(text, parts):
    p, a = parts[0][0].softmax(-1).max(0)
    q, b = parts[1][0].softmax(-1).max(0)
    if int(a) == int(b) == 0 and min(float(p), float(q)) >= 0.76:
        return b""
    # An ambiguous span cannot be silently treated as a pronoun.
    if not (1 <= int(a) <= int(b) <= len(text)) or min(float(p), float(q)) < 0.76:
        return None
    value = unicodedata.normalize("NFKC", text[int(a) - 1 : int(b)])
    return sha256(value.encode("utf8")).digest()[:16]


class TemporalAffect:
    def __init__(self, base, extension, voice):
        self.base, self.extension, self.voice = base, extension, voice

    @classmethod
    def load(cls, name=NAME):
        ck = restore(name)
        if ck["meta"]["labels"] != REQUEST or ck["meta"]["parent"] != BASE:
            raise ValueError("temporal memory mismatch")
        extended = DeltaReader()
        extended.load_state_dict(ck["model"])
        original = AffectiveMemory.load(BASE)
        extended.words = original.words
        extended.empty_age = original.empty_age
        return cls(original, extended.eval(), ShiftVoice.load())

    @torch.inference_mode()
    def step(self, state, text, turn, day, *, ablate=""):
        if ablate == "history":
            state = None
        text = normalize_self_report(text)
        vector = batch_text([text])[0]
        if vector.shape[-1] > 96:
            raise ValueError("input exceeds local attention width")
        heads = self.extension.features(vector)
        prob, idx = heads[3][0].softmax(0).max(0)
        relation = REQUEST[int(idx)] if float(prob) >= 0.88 else "base"
        identity = (
            signature(text, heads[4:]) if relation in ("report", "present_peer", "prior_peer") else b""
        )
        module = self.base if relation == "base" else self.extension
        new, decision = module.step(state, text, turn, day, ablate=ablate)
        trace = track(state, new, decision, identity)
        if relation in ("base", "report"):
            return trace, decision
        # A follow-up must not rewrite its own evidence. The reader may
        # abstain and defer to the prior system on uncertain observations.
        if any(v in ("current", "copy") for v in decision.change[:2]):
            new, decision = self.base.step(state, text, turn, day, ablate=ablate)
            return track(state, new, decision, b""), decision
        event = answer(trace, relation, identity)
        if event is None:
            return trace, decision
        mode, earlier, later, origins = event
        response = Recollection(
            action="exchange" if mode == "invite" else "affect_history",
            user=decision.user,
            peer=decision.peer,
            preference=decision.preference,
            sources=origins,
            confidence=float(prob),
            request=relation,
            change=decision.change,
            salience=(0.0, 0.0, 0.0),
            expression=mode,
            old_value=earlier,
            new_value=later,
            speaker=self.voice,
        )
        return trace, response
