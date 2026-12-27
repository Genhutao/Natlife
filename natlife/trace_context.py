"""A sparse multi-cue read of N1's fast and slow episodic projections.

The additional index stores a 128-bit Bloom filter per row and a receipt
per posting, independently of the learned directions. It is disposable and
reconstructed from the numeric profile. A sketch can exclude a candidate.
It cannot supply an answer, a witness, a confidence score or a positive match.
Only activated rows reach Refocus and the frozen lexical decoder.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from hashlib import blake2s
from struct import pack
from types import MappingProxyType

import torch

from .occasion_bank import Diary, Event, OccasionBank, Outcome
from .occasion_walk import begin, choice, visit
from .trace_context_dialogue import hear
from .trace_context_habits import rebind, recall


def bits(address):
    """Three bit positions bind a field to its numeric key, not a surface string."""
    field, code = address
    token = blake2s(field.encode("ascii") + b"\0" + code, digest_size=3).digest()
    return (1 << (token[0] & 127)) | (1 << (token[1] & 127)) | (1 << (token[2] & 127))


def receipt(entries, sketches):
    """An opened list must attest to both its row ids and their negative filters."""
    # A false negative caused by a damaged sketch could hide a second match.
    # Validate before filtering. A valid sketch collision still reaches visit().
    if any(type(i) is not int or not 0 <= i < len(sketches) for i in entries):
        return None
    tag = blake2s(pack(f"<{len(entries)}I", *entries), digest_size=8)
    try:
        tag.update(b"".join(sketches[i].to_bytes(16, "little") for i in entries))
    except (AttributeError, OverflowError):
        return None
    return len(entries), tag.digest()


@dataclass(frozen=True)
class Index(Mapping):
    """An immutable index, local to one tuple of events and its chronology."""

    lists: object
    sketches: tuple
    receipts: object
    owner: int

    @classmethod
    def build(cls, state):
        data = state.postings
        content = [0] * len(state.rows)
        for key, entries in data.items():
            mark = bits(key)
            for i in entries:
                content[i] |= mark
        checks = {key: receipt(entries, content) for key, entries in data.items()}
        return cls(data, tuple(content), MappingProxyType(checks), id(state.rows))

    def extend(self, rows):
        """Add an observation by updating only its own posting lists."""
        position = len(self.sketches)
        if len(rows) != position + 1:
            raise ValueError("wrong index length")
        data, checks, mark = dict(self.lists), dict(self.receipts), 0
        keys = tuple(c.address for c in rows[-1].indexed)
        for key in keys:
            mark |= bits(key)
        sketches = (*self.sketches, mark)
        for key in keys:
            prior = data.get(key, ())
            if (prior or key in checks) and (
                key not in checks or receipt(prior, self.sketches) != checks[key]
            ):
                raise ValueError("rebuild a damaged index from its profile before writing")
            data[key] = (*prior, position)
            checks[key] = receipt(data[key], sketches)
        return Index(MappingProxyType(data), sketches, MappingProxyType(checks), id(rows))

    def __getitem__(self, key):
        return self.lists[key]

    def __len__(self):
        return len(self.lists)

    def __iter__(self):
        return iter(self.lists)

    def size(self, key):
        return self.receipts.get(key, (0,))[0]

    def inspect(self, key, required):
        """Reject missing or shifted membership before trusting a uniqueness bound."""
        entries = self.lists.get(key, ())
        if not entries:
            return (), 0, "closed" if self.size(key) else "empty"
        if key not in self.receipts or receipt(entries, self.sketches) != self.receipts[key]:
            return (), len(entries), "damaged"
        return (
            tuple(i for i in entries if self.sketches[i] & required == required),
            len(entries),
            "ok",
        )


def index(state):
    """Call immediately after an admission, age eviction or profile restore."""
    if isinstance(state.postings, Index):
        if state.postings.owner != id(state.rows):
            raise ValueError("index belongs to another chronology")
        return state
    return replace(state, postings=Index.build(state))


@dataclass(frozen=True)
class Scan:
    field: str
    examined: int
    survivors: int
    integrity: str


@torch.inference_mode()
def walk(bank, state, focus, *, cursor=None, mask=(), batch=3, budget=12, scans=None):
    """Resume a bounded read. Training labels and unseen events are unavailable.

    A broken entrance yields no bound. Always let the trained route choose the
    next entrance; never certify uniqueness from an incomplete posting.
    """
    if batch < 1 or budget < 0 or focus.habit:
        raise ValueError("invalid walk parameters")
    state = index(state)
    start = begin(state, focus)
    if not start.addresses:
        return Outcome("missing", focus.target), None
    if cursor is None:
        cursor = start
    elif start.origin is not cursor.origin or (
        start.turn,
        start.day,
        start.target,
        start.addresses,
    ) != (cursor.turn, cursor.day, cursor.target, cursor.addresses):
        raise ValueError("cannot reuse a cursor for another question")
    table = state.postings
    sizes = tuple(table.size(a) for a in cursor.addresses)
    wanted = 0
    for a in cursor.addresses:
        wanted |= bits(a)
    for step in range(budget + 1):
        policy = choice(bank, cursor, sizes)
        if policy.action != "probe":
            break
        if step == budget:
            return Outcome(
                "budget", focus.target, probes=cursor.probes, visits=cursor.visits
            ), cursor
        key = cursor.addresses[policy.cue]
        if key[0] in mask:
            selected, inspected, status = (), 0, "closed"
        else:
            selected, inspected, status = table.inspect(key, wanted)
        if scans is not None:
            scans.append(Scan(key[0], inspected, len(selected), status))
        # visit() exposes just this opening, performs retention filtering,
        # intersects proven bounds, then compares activated directions.
        opened = replace(state, postings={key: selected})
        cursor = visit(bank, opened, focus, cursor, policy.cue, batch, ())
    final = policy.action
    winner = cursor.seen[policy.row] if final == "answer" else None
    matches = [(i, q) for i, sim, q, _ in cursor.seen if all(v > 0.85 for v in sim)]
    exact = tuple(i for i, q in matches if q > 0.75)
    if winner and (cursor.remainder or len(matches) != len(exact)):
        # An equally applicable episode missing the answer still competes,
        # whether the cue is lexical, temporal or a coarse learned category.
        final = "unverified"
    return bank.conclude(
        state,
        focus,
        final,
        winner[0] if winner else None,
        cursor.probes,
        cursor.visits,
        winner[3] if winner else 0,
        exact,
        policy.certainty,
    ), None


class TraceBank(OccasionBank):
    """Compatible with the existing occasion reader and private profile format."""

    @classmethod
    def from_bank(cls, base, *, reader=None):
        net = cls(
            base.reader,
            base.basis,
            base.control,
            base.quick,
            base.imprint,
            base.duration,
            capacity=base.capacity,
        )
        for name in ("identity", "hint", "pivot", "clause", "verify"):
            if hasattr(base, name):
                setattr(net, name, getattr(base, name))
        if reader:
            from .trace_context_reader import ContextReader

            net.context_reader = ContextReader.load(reader)
        return net.eval()

    def advance(self, state, day, turn):
        advanced = super().advance(state, day, turn)
        if (
            state is not None
            and advanced.rows is not state.rows
            and advanced.postings is state.postings
            and isinstance(state.postings, Index)
        ):
            # A periodic retention pass may have recreated the tuple with
            # exactly the same objects. Preserve identity for the cursor.
            if len(state.rows) != len(advanced.rows) or any(
                a is not b for a, b in zip(state.rows, advanced.rows, strict=True)
            ):
                raise ValueError("retention changed rows without rebuilding the index")
            advanced = replace(advanced, rows=state.rows)
        return index(advanced)

    def store(self, state, item, impact):
        state = index(state)
        # Fast path for a new observation. Repeated stories, corrections and
        # capacity eviction keep the original merge and displacement semantics.
        if item.action == "record" and len(state.rows) < self.capacity:
            when = state.day - max(0, item.days_ago)
            cells = tuple(self.unpack(item, state.day, state.turn, True).values())
            if len(cells) < 2 or when < 0 or not (0 <= impact <= 1 and 0 <= item.confidence <= 1):
                return state, None
            keys = frozenset(c.address for c in cells)
            first = min(keys, key=lambda key: (state.postings.size(key), key))
            options, _, status = state.postings.inspect(first, 0)
            if status not in ("damaged", "closed") and not any(
                state.rows[i].happened == when and state.rows[i].values() == keys for i in options
            ):
                event = Event(when, state.day, state.turn, cells, impact, item.confidence)
                rows = (*state.rows, event)
                postings = state.postings.extend(rows)
                learned = rebind(self, state, event)
                return Diary(
                    rows, None, state.turn, state.turn, state.day, learned, postings
                ), event
        admitted, changed = super().store(state, item, impact)
        if changed is None:
            return admitted, None
        return index(replace(admitted, habits=rebind(self, state, changed))), changed

    def answer(self, state, focus, *, mode="walk", budget=12, mask=(), batch=3):
        cursor = None
        if focus.habit:
            out = recall(self, state, focus)
        elif mode == "walk":
            out, cursor = walk(self, state, focus, budget=budget, mask=mask, batch=batch)
        else:
            out = super().retrieve(state, focus, mode=mode, budget=budget, mask=mask, batch=batch)
        return replace(
            state, focus=replace(focus, episode=out.episode), previous=0, pending=cursor
        ), out

    def retrieve(self, state, focus, *, mode="walk", budget=12, mask=(), batch=3):
        if focus.habit:
            return recall(self, state, focus)
        if mode == "walk":
            return walk(self, state, focus, budget=budget, mask=mask, batch=batch)[0]
        return super().retrieve(state, focus, mode=mode, budget=budget, mask=mask, batch=batch)

    resume_walk = staticmethod(walk)
    hear = staticmethod(hear)


def load(capacity=192, *, verify=True, reader=None):
    from .occasion_link import load as load_base

    return TraceBank.from_bank(load_base(capacity=capacity, verify=verify), reader=reader)
