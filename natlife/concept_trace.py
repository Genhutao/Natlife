"""A concept-addressed parameter bank shared by all steps of one retrieval.

After a write, a row has a numeric address, a learned-strength direction
for the next focus, and subword vectors. Only counts, dates and provenance
accompany the parameters. The observation and its lexical strings are not
saved. Subword vectors can be decoded and are not a privacy mechanism.
"""

from dataclasses import asdict, dataclass
from hashlib import sha256

import torch
from torch import nn
from torch.nn import functional as F

from .durability import Durability, features
from .imprint import Imprint
from .native_binding import FIELDS
from .native_projection import ADDRESS, HORIZON, WIDTH, Recall
from .path_binder import STEPS, PathBinder

LENGTH = WIDTH * (1 + HORIZON)
THRESHOLD = 0.76
MAX_SUPPORT = 8


@dataclass(frozen=True)
class Support:
    start: int
    last: int
    count: int
    longest: int
    salience: float
    certainty: float
    corrected: bool
    witnesses: tuple[int, ...]
    displaced: tuple[int, ...]
    stable: bool


@dataclass(frozen=True)
class Trace:
    result: Recall
    links: tuple[tuple[int, ...], ...]
    displaced: tuple[int, ...]


def _identity(basis):
    h = sha256()
    for tensor in basis.buffers():
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    h.update(str(basis.eos).encode())
    return h.hexdigest()


class ConceptRows(nn.Module):
    def __init__(self, short, long):
        super().__init__()
        if min(short, long) < 1:
            raise ValueError("invalid capacity")
        self.limits = (short, long)
        self.keys = nn.Parameter(torch.empty(0, ADDRESS), requires_grad=False)
        self.values = nn.Parameter(torch.empty(0, LENGTH), requires_grad=False)
        self.proof = ()

    def __len__(self):
        return len(self.proof)

    def replace(self, keys, values, proof):
        if (
            keys.shape != (len(proof), ADDRESS)
            or values.shape != (len(proof), LENGTH)
            or any(sum(p.stable == k for p in proof) > n for k, n in enumerate(self.limits))
        ):
            raise ValueError("parameter layout exceeds capacity")
        self.keys = nn.Parameter(keys.detach(), requires_grad=False)
        self.values = nn.Parameter(values.detach(), requires_grad=False)
        self.proof = tuple(proof)

    def remove(self, ids):
        if not ids:
            return
        keep = [i for i in range(len(self)) if i not in ids]
        self.replace(self.keys[keep], self.values[keep], [self.proof[i] for i in keep])

    def find(self, key):
        if len(self):
            similarity, index = (self.keys @ key).max(0)
            if float(similarity) > 0.979:
                return int(index)
        return None

    def put(self, key, vector, p, idx):
        if idx is not None:
            self.remove({idx})
        # Fast directions and consolidated directions have separate budgets.
        inside = [i for i, t in enumerate(self.proof) if t.stable == p.stable]
        if len(inside) >= self.limits[int(p.stable)]:
            oldest = min(
                inside,
                key=lambda i: (
                    self.proof[i].last,
                    self.proof[i].count,
                    self.proof[i].salience,
                    self.proof[i].witnesses[-1],
                ),
            )
            self.remove({oldest})
        self.replace(
            torch.cat([self.keys, key[None]]), torch.cat([self.values, vector[None]]), (*self.proof, p)
        )


class ConceptTrace(nn.Module):
    """Causal parameter updates with no text cache, example bank or extra prompt."""

    def __init__(self, reader, basis, update, duration, short=48, long=96):
        super().__init__()
        self.reader = reader
        self.basis = basis
        self.imprint = update
        self.duration = duration
        self.rows = ConceptRows(short, long)
        self.day = -1
        self.turn = 0

    @classmethod
    def load(cls, basis, **kwargs):
        return cls(PathBinder.load(), basis, Imprint.load(), Durability.load(), **kwargs)

    @property
    def dynamic_parameters(self):
        return self.rows.keys.numel() + self.rows.values.numel()

    def _retained(self, day, turn):
        tags = self.rows.proof
        if not tags:
            return torch.empty(0)
        first, last, count, impact, corrected, longest, seen = torch.tensor(
            [
                (p.start, p.last, p.count, p.salience, p.corrected, p.longest, p.witnesses[-1])
                for p in tags
            ],
            dtype=torch.float64,
        ).unbind(-1)
        span = last - first
        history = features(count, span, impact, corrected, span / (count - 1).clamp_min(1), longest)
        return self.duration(history, day - last, turn - seen).sigmoid()

    @torch.no_grad()
    def advance(self, day):
        if type(day) is not int or day < 0 or day < self.day:
            raise ValueError("chronological dates required")
        if day != self.day or self.turn % 16 == 0:
            probability = self._retained(day, self.turn)
            remove = {
                i
                for i, p in enumerate(self.rows.proof)
                if float(probability[i]) < 0.08 or (not p.stable and day - p.last > 14)
            }
            self.rows.remove(remove)
        self.day = day

    @torch.no_grad()
    def observe(self, text, day, turn, *, impact=0.5, without_prior=False):
        if type(turn) is not int or turn <= self.turn or not 0 <= impact <= 1:
            raise ValueError("bad observation")
        self.advance(day)
        self.turn = turn
        intent = self.reader.interpret(text)
        if intent is None or intent.following or intent.confidence < THRESHOLD:
            return 0
        pending = []
        for p in intent.cues:
            if p.operation != "write" or not p.value or p.confidence < THRESHOLD:
                continue
            lexical = self.basis.lexical(p.value)
            if lexical is None:
                continue
            try:
                key = self.basis.address(p)
                link = self.basis.cue(p.value)
            except ValueError:
                continue
            # A single message may contain two facts; contradictory simultaneous
            # values with the same address are ambiguous and have no order.
            if any(float(key @ z[0]) > 0.979 for z in pending):
                return 0
            pending.append((key, link, lexical, p.confidence))
        return sum(self._write(k, v, t, prob, impact, without_prior) for k, v, t, prob in pending)

    def _write(self, key, link, lexical, certainty, impact, without_prior):
        r = self.rows
        idx = r.find(key)
        tag = r.proof[idx] if idx is not None else None
        same = False
        if tag:
            score = F.cosine_similarity(
                r.values[idx, WIDTH:].view(-1, WIDTH), lexical.view(-1, WIDTH), dim=1
            )
            same = float(score.min()) > 0.90
            if same and tag.last == self.day:
                return 0
        if same:
            prev = None if without_prior else r.values[idx, :WIDTH]
            count = tag.count
            first = tag.start
            gap = self.day - tag.last
            burden = self.turn - tag.witnesses[-1] - 1
            refs = (*tag.witnesses[-(MAX_SUPPORT - 1) :], self.turn)
            displaced = tag.displaced
            longest = max(gap, tag.longest)
            certainty = min(tag.certainty, certainty)
            impact = (tag.salience * count + impact) / (count + 1)
        else:
            prev = None
            first = self.day
            count = gap = burden = longest = 0
            refs = (self.turn,)
            displaced = tag.witnesses if tag else ()
        vector = self.imprint.update(link, prev, count, gap, impact, certainty, bool(displaced), burden)
        magnitude = float(vector.norm())
        if not 0 < magnitude <= 1.001:
            raise ValueError("invalid update")
        stable = count + 1 >= 3 and self.day - first >= 4 and magnitude >= 0.80
        new = Support(
            first,
            self.day,
            count + 1,
            longest,
            impact,
            certainty,
            bool(displaced),
            refs,
            displaced,
            stable,
        )
        # A changed observation removes the old value entirely. Superseded
        # witnesses remain available as provenance, never as valid answers.
        payload = torch.cat([vector, lexical * magnitude])
        r.put(key, payload, new, idx)
        return 1

    @torch.no_grad()
    def recall(self, text, day, *, without="", exclude=()):
        self.advance(day)
        intent = self.reader.interpret(text)
        if intent is None or len(intent.cues) != 1 or intent.confidence < THRESHOLD:
            return None
        p = intent.cues[0]
        if p.operation != "read" or p.confidence < THRESHOLD:
            return None
        if len(intent.following) > STEPS or without == "all" or not len(self.rows):
            return None
        try:
            key = self.basis.address(p)
        except ValueError:
            return None
        if without == "subject":
            key = key.clone()
            key[WIDTH:] = 0
        return self.walk(
            key,
            intent.following,
            without=without,
            exclude=exclude,
            certainty=min(p.confidence, intent.confidence),
        )

    @torch.no_grad()
    def walk(self, key, following, *, without="", exclude=(), certainty=1.0):
        rows = self.rows
        if without not in ("", "all", "subject", "carry", "recent", "durable"):
            raise ValueError("unknown intervention")
        if not len(rows) or without == "all" or len(following) > STEPS:
            return None
        removed = set(exclude)
        available = rows.keys.new_tensor(
            [
                not (
                    removed.intersection(p.witnesses)
                    or (without == "recent" and not p.stable)
                    or (without == "durable" and p.stable)
                )
                for p in rows.proof
            ]
        )
        probability = self._retained(self.day, self.turn)
        level = rows.values[:, :WIDTH].norm(dim=-1)
        retained = available * probability * rows.keys.new_tensor([p.certainty for p in rows.proof])
        active = retained * (0.6 + 0.4 * level.clamp(0, 1))
        links = []
        visited = []
        stale = []
        stable = True
        for i in range(1 + len(following)):
            similarity = rows.keys @ key
            strength = (90 * (similarity.clamp(max=1) - 1)).exp() * active
            val, chosen = strength.max(0)
            if float(val) < 0.33:
                return None
            pos = int(chosen)
            tag = rows.proof[pos]
            certainty = min(certainty, float(val))
            links.append(tag.witnesses)
            stale.extend(tag.displaced)
            stable = stable and tag.stable
            # Sharp soft attention still operates directly on numeric factors.
            mix = strength.pow(3)
            vector = (mix / mix.sum()) @ rows.values
            # If a chain returns to a subject under the very same relation,
            # the numeric candidate is a circular reference, not a destination.
            visited.append(key)
            pointer = F.normalize(vector[:WIDTH], dim=0)
            same_axis = F.normalize(
                torch.cat([F.normalize(key[:WIDTH], dim=0), pointer, self.basis.empty]), dim=0
            )
            if any(float(same_axis @ old) > 0.979 for old in visited):
                return None
            if i == len(following):
                break
            active[pos] = 0
            if without == "carry":
                return None
            axis = self.basis.relations[FIELDS.index(following[i])]
            key = F.normalize(torch.cat([axis, pointer, self.basis.empty]), dim=0)
        sources = tuple(dict.fromkeys(s for chain in links for s in chain))
        answer = Recall(vector[WIDTH:].view(HORIZON, WIDTH), certainty, sources, stable)
        return Trace(answer, tuple(links), tuple(dict.fromkeys(stale)))

    def snapshot(self):
        return dict(
            version=1,
            basis=_identity(self.basis),
            day=self.day,
            turn=self.turn,
            keys=self.rows.keys.detach().clone(),
            values=self.rows.values.detach().clone(),
            proof=[asdict(t) for t in self.rows.proof],
        )

    def restore(self, snapshot):
        if snapshot["version"] != 1 or snapshot["basis"] != _identity(self.basis):
            raise ValueError("different numeric basis")
        day, turn = snapshot["day"], snapshot["turn"]
        if type(day) is not int or day < -1 or type(turn) is not int or turn < 0:
            raise ValueError("invalid time")
        proof = tuple(Support(**x) for x in snapshot["proof"])
        keys = snapshot["keys"]
        values = snapshot["values"]
        for t in proof:
            if not (
                0 <= t.start <= t.last <= day
                and 1 <= t.count <= t.last - t.start + 1
                and 0 <= t.salience <= 1
                and 0 <= t.certainty <= 1
                and type(t.stable) is bool
                and t.corrected == bool(t.displaced)
                and len(t.witnesses) == min(MAX_SUPPORT, t.count)
                and len(t.displaced) <= MAX_SUPPORT
                and all(type(i) is int and 0 < i <= turn for i in t.witnesses + t.displaced)
                and t.witnesses == tuple(sorted(set(t.witnesses)))
            ):
                raise ValueError("invalid provenance")
        if keys.shape != (len(proof), ADDRESS) or values.shape != (len(proof), LENGTH):
            raise ValueError("invalid matrix layout")
        if any(x.dtype != torch.float32 or not torch.isfinite(x).all() for x in (keys, values)):
            raise ValueError("invalid parameter values")
        if any(
            t.stable and (t.count < 3 or t.last - t.start < 4 or float(values[i, :WIDTH].norm()) < 0.8)
            for i, t in enumerate(proof)
        ):
            raise ValueError("unsupported consolidation")
        self.rows.replace(keys.clone(), values.clone(), proof)
        self.day = day
        self.turn = turn
