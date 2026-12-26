"""Session-level native fast weights for the optional Adhara2 dialogue expert.

Store only occupied matrix blocks. Identifiers and dates audit accepted writes.
They cannot decide what to remember, which value wins, or what to generate.
"""

from dataclasses import dataclass
from threading import RLock

import torch

from .native_pattern_runtime import INTENTS, MARGIN, Pattern, block, load
from .native_plastic import DIM, GROUP, UNITS, agreement, pack
from .native_trace import CAP, FIELDS, STEPS, WRITE_SCALE, batch
from .occasion_dialogue import Recall

MAX_REFERENCES = 12


@dataclass(frozen=True)
class History:
    day: int
    indices: tuple
    first: torch.Tensor
    second: torch.Tensor
    references: tuple

    def packed(self):
        # list only numbers and native matrix slices. Do not serialize the
        # original model, embeddings, prompt cache or messages.
        return self.day, self.indices, self.first, self.second, self.references

    @classmethod
    def unpack(cls, packed, day, turn):
        stamp, indices, first, second, refs = packed
        if type(stamp) is not int or not 1 <= stamp <= day:
            raise ValueError("invalid native memory date")
        if (
            type(indices) is not tuple
            or not 0 < len(indices) <= UNITS
            or any(type(i) is not int or not 0 <= i < UNITS for i in indices)
            or indices != tuple(sorted(set(indices)))
        ):
            raise ValueError("invalid fast-weight blocks")
        for x in (first, second):
            if (
                not isinstance(x, torch.Tensor)
                or x.device.type != "cpu"
                or x.layout != torch.strided
                or x.dtype != torch.float32
                or tuple(x.shape) != (len(indices), GROUP, DIM)
                or not torch.isfinite(x).all()
            ):
                raise ValueError("incompatible native matrix")
        if type(refs) is not tuple or len(refs) != len(indices):
            raise ValueError("incompatible trace sources")
        used = set()
        for history in refs:
            if type(history) is not tuple or len(history) > MAX_REFERENCES:
                raise ValueError("unbounded source history")
            d = t = 0
            for when, source in history:
                if (
                    type(when) is not int
                    or type(source) is not int
                    or not d < when <= stamp
                    or not t < source <= turn
                    or source in used
                ):
                    raise ValueError("invalid native source")
                d, t = when, source
                used.add(t)
        return cls(stamp, indices, first.detach().clone(), second.detach().clone(), refs)

    def metrics(self):
        return dict(
            blocks=len(self.indices),
            parameters=self.first.numel() + self.second.numel(),
            supported=sum(len(r) >= 2 for r in self.references),
            dates=len({d for r in self.references for d, _ in r}),
        )


def statistics(state):
    return state.metrics() if state else dict(blocks=0, parameters=0, supported=0, dates=0)


class TracedPattern(Pattern):
    """Record the native address actually selected, without changing its score."""

    def __init__(self, fw, net, gate):
        super().__init__(fw, net, gate)
        self.selected = None
        self.winner = None
        self.discarded = set()
        self.in_match = False

    def reset(self):
        super().reset()
        self.winner = self.selected = None
        self.discarded.clear()

    def match(self, key, latest):
        self.selected = None
        self.in_match = True
        try:
            return super().match(key, latest)
        finally:
            self.in_match = False

    def value(self, idx):
        if self.in_match:
            self.selected = int(idx)
        return super().value(idx)

    def commit(self, idx, row, value=None):
        if value is not None:
            self.winner = int(idx)
        return super().commit(idx, row, value)

    def drop(self, idx):
        self.discarded.add(int(idx))
        return super().drop(idx)

    def allocate(self, cols, competitors):
        idx = super().allocate(cols, competitors)
        self.discarded.add(idx)
        return idx

    def revoke(self, key, value):
        # Withdrawing "A" must not erase another observation "B" at this key.
        # The comparator sees the existing weight blocks, not source strings.
        candidates = ((self.columns()[:, 0] @ key) >= MARGIN).nonzero().flatten().tolist()
        matching = [i for i in candidates if agreement(self.value(i), value) >= 0.91]
        for i in matching:
            self.drop(i)
        return len(matching)

    def forget_source(self, state, source):
        if not state or not source:
            return False
        for i, refs in zip(state.indices, state.references, strict=True):
            if any(turn == source for _, turn in refs):
                self.drop(i)
                return True
        return False

    def reopen(self, state):
        self.reset()
        if state is None:
            return
        m = self.memory
        for n, i in enumerate(state.indices):
            m.live_W1[:, block(i)].copy_(state.first[n].T)
            m.live_W2[block(i)].copy_(state.second[n])

    def freeze(self, prior, day, turn=None):
        rows = {} if not prior else dict(zip(prior.indices, prior.references, strict=True))
        for i in self.discarded:
            rows.pop(i, None)
        if self.winner is not None and turn is not None:
            history = tuple((d, t) for d, t in rows.get(self.winner, ()) if d != day)
            rows[self.winner] = (*history, (day, turn))[-MAX_REFERENCES:]
        ids = tuple((self.columns()[:, 0].norm(dim=1) > 0.5).nonzero().flatten().tolist())
        if not ids:
            return None
        m = self.memory
        a = torch.stack([m.live_W1[:, block(i)].T for i in ids])
        b = torch.stack([m.live_W2[block(i)] for i in ids])
        return History(day, ids, a, b, tuple(rows.get(i, ()) for i in ids))


class DayMemory:
    def __init__(self, runtime, voice=None):
        self.runtime = runtime
        self.voice = voice
        self.lock = RLock()

    @classmethod
    def trained(cls, reader="days9", voice=None):
        model, _, _ = load("studio224", reader, "d1", 1)
        return cls(TracedPattern(model.fw, model.net, model.gate), voice)

    @torch.inference_mode()
    def advance(self, previous, day):
        if not previous or day <= previous.day:
            return previous
        with self.lock:
            rt = self.runtime
            try:
                rt.reopen(previous)
                rt.advance(min(day - previous.day, 10**6))
                return rt.freeze(previous, day)
            finally:
                rt.reset()

    @torch.inference_mode()
    def turn(self, previous, text, day, turn, *, move=None, origin=0, mood=None, variant=0):
        ordinal = day.toordinal()
        if not text or len(text) >= CAP or (previous and previous.day > ordinal):
            return previous, None
        with self.lock:
            rt = self.runtime
            try:
                previous = self.advance(previous, ordinal)
                rt.reopen(previous)
                if move == "erase":
                    if rt.forget_source(previous, origin):
                        return rt.freeze(previous, ordinal), None
                    return previous, None
                return self._step(rt, previous, text, day, turn, move, mood, variant)
            finally:
                rt.reset()

    def _step(self, rt, previous, text, day, turn, move, mood, variant):
        # Calendar metadata is supplied by the event clock at write time.
        # The question is encoded without any extra prompt or past messages.
        event = f"{day.month}月{day.day}日，" + text
        samples = [text] + ([event] if len(event) < CAP else [])
        item = batch(rt.fw.tokenizer, samples)
        out = rt.net(item)
        roles = out.role.softmax(-1)
        fields = out.field[:, 0].softmax(-1)
        query = float(roles[0, 2:4].sum() * (1 - fields[0, 0]))
        if query >= 0.97:
            if previous is None:
                return previous, None
            neighbors = int(((rt.columns()[:, 0] @ out.cue[0, 0]) >= MARGIN).sum())
            if not neighbors:
                return previous, None
            answer = rt.generate(text)
            if not answer["active"] or not answer["text"]:
                return previous, None
            refs = dict(zip(previous.indices, previous.references, strict=True)).get(rt.selected, ())
            sources = tuple(t for _, t in refs)
            details = dict(
                event="day_memory",
                field=answer["field"],
                selected=rt.selected is not None,
                candidates=neighbors,
                signal=answer["signal"],
                confidence=answer["role"],
                sources=list(sources),
            )
            return previous, Recall(answer["text"], sources, details)
        if query > 0.1 or len(samples) < 2:
            return previous, None
        mode = INTENTS[int(roles[1].argmax())]
        certainty = roles[1].max() * (1 - fields[1, 0])
        if mode not in ("event", "replace", "withdraw") or float(certainty) < 0.98:
            return previous, None
        if move == "avoid" and mode != "withdraw":
            return previous, None
        if mode != "withdraw" and float(out.field[1, 1].softmax(-1)[FIELDS.index("intention")]) < 0.85:
            return previous, None
        # A change of preference in the brief focus must update the same
        # subject's address even if the dated wording looked like an event.
        if mode == "event" and move == "change" and int(fields[1].argmax()) == FIELDS.index("meal"):
            mode = "replace"
        spans = out.spans[1, 0].argmax(-1).tolist()
        if not spans[2][0] or spans[2][1] < spans[2][0]:
            return previous, None
        seq = rt.net.values(item.select(torch.tensor([1])), out.spans[1:2], torch.arange(STEPS)[None])[
            0, 0
        ]
        value = WRITE_SCALE * pack(seq)
        key, stamp = out.cue[1]
        if mode == "withdraw":
            changed = rt.revoke(key, value)
        else:
            changed = rt.observe(key, stamp, value, certainty, mode)
        state = rt.freeze(previous, day.toordinal(), turn) if changed else previous
        if self.voice is None:
            return state, None
        field = FIELDS[int(fields[1].argmax())]
        # Only the neural consolidation score can authorize a claim of repetition.
        repeated = False
        refs = (turn,)
        if mode == "event" and rt.winner is not None:
            repeated = bool(rt.scores(rt.columns())[rt.winner, 0] >= 0.5)
            if repeated:
                trace = state.references[state.indices.index(rt.winner)]
                refs = tuple(t for _, t in trace)
        parts = tuple(event[a - 1 : b] if 0 < a <= b <= len(event) else "" for a, b in spans)
        response = self.voice.express(field, parts, mode, repeated, mood, variant)
        if not response:
            return state, None
        details = dict(
            event="day_memory",
            field=field,
            action=mode,
            changed=bool(changed),
            repeated=repeated,
            confidence=round(float(certainty), 5),
            sources=list(refs),
        )
        return state, Recall(response, refs, details)
