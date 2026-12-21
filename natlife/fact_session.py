"""Immutable concept records for N1. Older turns keep fewer possible copy starts."""

from dataclasses import dataclass
from datetime import date

import torch
from torch.nn import functional as F

from .fact_model import LENGTH, OUTCOMES, Trace
from .timeline import batch_text, decode


@dataclass(frozen=True)
class Note:
    turn: int
    day: date
    key: torch.Tensor
    values: torch.Tensor
    priority: torch.Tensor

    @property
    def size(self):
        return sum(t.numel() * t.element_size() for t in (self.key, self.values, self.priority))

    def compact(self, k):
        if len(self.key) <= k:
            return self
        keep = self.priority.float().topk(k).indices.sort().values
        return Note(self.turn, self.day, self.key[keep], self.values[keep], self.priority[keep])


@dataclass(frozen=True)
class Finding:
    kind: str
    words: tuple[str, ...]
    sources: tuple[int, ...]
    confidence: float
    spans: tuple[float, ...]
    bridge: int | None = None
    weight: float = 0.0
    form: str = "plain"
    perspective: float = 0.0

    def spoken(self):
        if self.form=="implicit_peer":
            # A learned implicit speaker is supported by an action span, not by a
            # literal pronoun. Do not change or invent the corresponding source ID.
            return ("你",) if len(self.words)==len(self.sources)==1 and self.perspective>=.83 else ()
        if self.form not in ("peer", "self"):
            return self.words
        # Do not replace a name or object just because the form head believes
        # the answer should be a speaker. Both pointers must agree.
        from .participant_model import FORMS, SURFACES

        original = "我" if self.form == "peer" else "你"
        if self.words != (original,) or self.perspective < 0.70:
            return ()
        return (SURFACES[FORMS.index(self.form)],)

    def score(self):
        return min([self.confidence, *self.spans])


@dataclass(frozen=True)
class Book:
    notes: tuple[Note, ...] = ()
    recent: int = 6
    capacity: int = 128
    compact: int = 8
    days: int = 32

    def available(self, day):
        return tuple(n for n in self.notes if 0 <= (day - n.day).days < self.days)

    @torch.inference_mode()
    def add(self, model, text, day, turn):
        if self.notes and (day < self.notes[-1].day or turn <= self.notes[-1].turn):
            raise ValueError("records must arrive in order")
        if not self.capacity or not self.compact or self.recent < 0 or self.days < 1:
            raise ValueError("invalid limits")
        ids, _ = batch_text([text])
        row = model.write(ids)
        values = F.pad(ids[0, 1:-1], (0, LENGTH - 1)).unfold(0, LENGTH, 1)
        new = Note(
            turn, day, row.key[0, 1:-1].half(), values.to(torch.int16), row.priority[0, 1:-1].half()
        )
        old = (*self.available(day), new)[-self.capacity :]
        updated = tuple(
            n if len(old) - i <= self.recent else n.compact(self.compact) for i, n in enumerate(old)
        )
        return Book(updated, self.recent, self.capacity, self.compact, self.days)

    @torch.inference_mode()
    def recall(self, model, text, day, ablate=""):
        notes = self.available(day)
        if not notes:
            return Finding("missing", (), (), 0.0, ())
        pad = torch.nn.utils.rnn.pad_sequence
        keys = pad([n.key for n in notes], batch_first=True).float()[None]
        values = pad([n.values for n in notes], batch_first=True).long()
        ids = values[:, :, 0][None]
        pri = pad([n.priority for n in notes], batch_first=True, padding_value=-10000.0).float()[None]
        trace = Trace(keys, ids, ids >= 8, pri)
        q = model.write(batch_text([text])[0])
        lag = torch.tensor([[notes[-1].turn - n.turn for n in notes]])
        pred = model.read(trace, q, lag, ablate=ablate)
        conf, index = pred.kind[0].softmax(-1).max(0)
        kind = OUTCOMES[int(index)]
        words = []
        sources = []
        rating = []
        for j in range(int(index) - 1):
            p, where = pred.start[0, j].softmax(-1).max(0)
            score, offset = pred.length[0, j, int(where)].softmax(-1).max(0)
            i, k = divmod(int(where), values.size(1))
            candidate = values[i, k, : int(offset) + 1].tolist()
            try:
                value = decode(candidate)
            except (UnicodeDecodeError, ValueError):
                return Finding("missing", (), (), 0.0, ())
            words.append(value)
            sources.append(notes[i].turn)
            rating.append(float(p * score))
        bridge = None
        weight = 0.0
        if words and hasattr(pred, "bridge") and ablate not in ("concept", "association", "bridge"):
            # We expose the strongest *candidate* intermediate row, not a verified proof.
            heat = pred.bridge[0].softmax(-1).reshape(len(notes), -1).sum(-1)
            peak, slot = heat.max(0)
            if notes[int(slot)].turn not in sources:
                bridge = notes[int(slot)].turn
                weight = float(peak)
        form = "plain"
        confidence = 0.0
        if hasattr(pred, "form"):
            from .exchange_model import FORMS
            probability, choice = pred.form[0].softmax(-1).max(0)
            form = FORMS[int(choice)]
            confidence = float(probability)
        return Finding(kind, tuple(words), tuple(sources), float(conf), tuple(rating), bridge, weight, form, confidence)
