"""Bounded, directed episodes; a statement is encoded once and never appended to a prompt.

No question words are inspected here. The reader predicts the address, update
and view. References bind roles of one episode, never a Cartesian product
of people from distinct events.
"""

from dataclasses import dataclass, replace

import torch

from .participant_frame_voice import CONCEPTS, VIEWS, FrameVoice
from .participant_net import ACTS, EDIT, FAMILY, PERSON, Reader, batch

MAX_EVENTS = 6
MAX_AGE = 8
ROLE_VIEWS = {
    "relay": frozenset(
        ("none", "chain", "source", "via", "target", "speaker", "listener", "quote", "forward")
    ),
    "teach": frozenset(("none", "pair", "teacher", "student", "topic", "ask", "show")),
}


@dataclass(frozen=True)
class Parse:
    family: str
    edit: str
    act: str
    slots: tuple
    pronouns: tuple
    presence: tuple
    confidence: float
    anchor: float


@dataclass(frozen=True)
class Slot:
    value: str
    who: str
    turns: tuple
    presence: tuple = ()

    def project(self):
        return {"user": "你", "agent": "我"}.get(self.who, self.value)


@dataclass(frozen=True)
class Record:
    family: str
    roles: tuple
    last: int
    confidence: float


@dataclass(frozen=True)
class FrameState:
    day: int = 0
    entries: tuple = ()


@dataclass(frozen=True)
class Read:
    text: str
    sources: tuple
    act: str
    family: str
    edit: str
    confidence: float
    known: bool

    def report(self):
        return dict(
            operation="participants",
            family=self.family,
            view=self.act,
            edit=self.edit,
            confidence=round(self.confidence, 6),
            known=self.known,
            sources=list(self.sources),
        )


@torch.inference_mode()
def parse(reader, texts):
    if not texts:
        return []
    family, edit, act, spans, pov, mentions = reader(batch(texts))
    predictions = [score.softmax(-1).max(-1) for score in (family, edit, act, spans, pov)]
    out = []
    for j, text in enumerate(texts):
        labels = [v[j].tolist() for score, v in predictions]
        certainty = [float(score[j].min()) for score, v in predictions]
        f, e, a, limits, who = labels
        regions = list(zip(limits[::2], limits[1::2], strict=True))
        values = []
        used = set()
        for i, (left, right) in enumerate(regions):
            if left == right == 0:
                values.append("")
                continue
            region = set(range(left, right + 1))
            if not 0 < left <= right <= len(text) or used & region or (i < 3 and right - left >= 8):
                break
            used.update(region)
            values.append(text[left - 1 : right])
        if len(values) != 4 or any(bool(v) != bool(w) for v, w in zip(values[:3], who, strict=True)):
            out.append(None)
            continue
        out.append(
            Parse(
                FAMILY[f],
                EDIT[e],
                ACTS[a],
                tuple(values),
                tuple(PERSON[x] for x in who),
                tuple(mentions[j].gt(0).tolist()),
                min(certainty[:3]),
                min(certainty[3:]),
            )
        )
    return out


def bind(row, turn, without=""):
    roles = []
    for i, v in enumerate(row.slots):
        who = row.pronouns[i] if i < 3 else "body"
        if without == "pov" and i < 3:
            who = "name"
        roles.append(Slot(v, who, (turn,), row.presence if i == 3 else ()) if v else None)
    return tuple(roles)


def distinct(roles):
    names = [x.value for x in roles[:3] if x]
    return len(names) == len(set(names))


def choose(entries, family, keys, join=False):
    eligible = []
    for item in reversed(entries):
        if item.family != family:
            continue
        wanted = [(slot, view) for slot, view in zip(item.roles, keys, strict=True) if view]
        # A partial event can be completed using a shared named role.
        if join:
            wanted = [(slot, v) for slot, v in wanted if slot]
            if not wanted:
                continue
        if all(slot and slot.value == view.value for slot, view in wanted):
            eligible.append(item)
            if not wanted:
                break
    if len(eligible) == 1:
        return eligible[0], ""
    return None, "ambiguous" if eligible else "missing"


def rebind(entry, row, keys, turn):
    values = list(entry.roles)
    if row.edit == "invert":
        values[0], values[2] = values[2], values[0]
        for i in (0, 2):
            if values[i]:
                values[i] = replace(values[i], turns=(*values[i].turns, turn))
    else:
        for i, k in enumerate(keys):
            if k and not (row.edit == "join" and values[i]):
                values[i] = k
    return Record(row.family, tuple(values), turn, min(entry.confidence, row.confidence, row.anchor))


def projection(row, roles):
    a, b, c, o = roles
    act = row.act
    if act == "none":
        if row.family == "teach":
            act = "topic_pair" if o else "pair"
        else:
            act = "chain" if b and c else "incomplete" if b else "via_gap"
    if act == "show":
        return "show_gap"
    if act == "ask":
        if not c or c.who != "agent":
            return "missing"
        return "ask_topic" if o else "ask"
    if act in ("speaker", "listener"):
        if not o:
            return "empty_body"
        if not o.presence[int(act == "listener")]:
            return "no_referent"
    if act in ("forward", "quote") and not o:
        return "empty_body"
    if not all(roles[CONCEPTS.index(c)] for c in VIEWS[act]):
        return "missing"
    return act


class Frames:
    def __init__(self, reader, voice):
        self.reader = reader
        self.voice = voice

    @classmethod
    def load(cls, name="n1_participant_frames"):
        if name.startswith("n1_participant_frames_mix"):
            from .participant_mixture import Mixture

            return cls(Mixture.load(name), FrameVoice.load())
        return cls(Reader.load(name), FrameVoice.load())

    def step(self, state, text, turn, day, *, without=""):
        if not text or len(text) > 94:
            return state, None
        row = parse(self.reader, [text])[0]
        return self.apply(state, row, turn, day, without=without)

    def alongside(self, state, text, turn, day, *, without=""):
        """A reported fact may also carry a directed message in this event.

        A second observation can bind a complete utterance. It cannot patch
        another event, query someone else's record or change epistemic status.
        """
        candidate, read = self.step(state, text, turn, day, without=without)
        if (
            read is None
            or not read.known
            or read.family != "relay"
            or read.edit != "new"
            or not candidate.entries
            or not all(candidate.entries[-1].roles)
        ):
            return state, None
        return candidate, read.report()

    def apply(self, state, row, turn, day, *, without=""):
        if state is None or state.day != day or without == "memory":
            state = FrameState(day)
        entries = tuple(e for e in state.entries if 0 < turn - e.last <= MAX_AGE)
        state = FrameState(day, entries)
        if row is None or row.family == "pass" or row.confidence < 0.82 or row.anchor < 0.53:
            return state, None
        if row.act not in ROLE_VIEWS[row.family] or row.family == "teach" and row.slots[1]:
            return state, None
        keys = bind(row, turn, without)
        if not distinct(keys):
            return state, None
        error = ""
        if row.edit == "read":
            if row.act == "none":
                return state, None
            entry, error = choose(entries, row.family, keys)
            # Generic requests for a demonstration belong to the open
            # conversation unless there is a teaching event to ground them.
            if not entry and row.act in ("show", "ask"):
                return state, None
        elif row.edit == "new":
            if not keys[0] or not (keys[1] or keys[2]):
                return state, None
            entry = Record(row.family, keys, turn, min(row.anchor, row.confidence))
            # A new binding for a familiar pair replaces that pair's old
            # statement, without erasing conversations with other actors.
            actors = {v.value for v in keys[:3] if v}
            entries = tuple(
                e
                for e in entries
                if e.family != row.family or len(actors & {v.value for v in e.roles[:3] if v}) < 2
            )
        else:
            if row.edit != "invert" and not any(keys):
                return state, None
            if row.edit == "invert" and any(keys):
                return state, None
            if without == "join":
                return state, None
            old, error = choose(
                entries, row.family, keys if row.edit == "join" else (None,) * 4, row.edit == "join"
            )
            if not old:
                return state, None
            entry = rebind(old, row, keys, turn)
            if not distinct(entry.roles):
                return state, None
            entries = tuple(e for e in entries if e is not old)
        if entry and row.edit != "read":
            state = FrameState(day, (*entries, entry)[-MAX_EVENTS:])
        roles = entry.roles if entry else (None,) * 4
        style = error or projection(row, roles)
        known = style not in ("ambiguous", "missing", "no_referent", "empty_body")
        if style in ("ask", "ask_topic", "show_gap"):
            needs = "AC" + VIEWS[style]
        elif style in ("speaker", "listener"):
            needs = VIEWS[style] + "O"
        else:
            needs = VIEWS[style]
        use = {CONCEPTS.index(k) for k in needs}
        if row.edit == "read":
            use.update(i for i, k in enumerate(keys) if k)
        if not known:
            use.clear()
        sources = tuple(sorted({t for i in use if roles[i] for t in roles[i].turns}))
        values = tuple(v.project() if v else "" for v in roles)
        text = self.voice.render(style, values, turn)
        confidence = min(row.confidence, row.anchor, entry.confidence if entry else 1.0)
        return state, Read(text, sources, style, row.family, row.edit, confidence, known)
