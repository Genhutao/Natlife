"""A session-local fast low-rank projection for Adhara's lexical head.

The one-event reader proposes a concept, two optional arguments and a span.
Only numeric factors, support dates and provenance survive an observation.
The model's ordinary causal forward consumes just the current question and
its own preceding output tokens. No label or reference string enters it.

The closed-form updates here are an experimental delta rule, not SGD on
the pretrained backbone. Retention constants are explicit design choices.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from math import exp, log

import torch
from torch import nn
from torch.nn import functional as F

from .native_binding import FIELDS

HORIZON = 13
WIDTH = 128
ADDRESS = WIDTH * 3


@dataclass(frozen=True)
class Lineage:
    first: int
    last: int
    days: int
    support: tuple
    certainty: float


@dataclass(frozen=True)
class Recall:
    projection: torch.Tensor
    confidence: float
    sources: tuple
    consolidated: bool


class FastFactors(nn.Module):
    """W = down.T @ up, written online by adding and correcting rank-one terms."""

    def __init__(self, limit):
        super().__init__()
        if limit < 1:
            raise ValueError("positive capacity required")
        self.limit = limit
        self.down = nn.Parameter(torch.empty(0, ADDRESS), requires_grad=False)
        self.up = nn.Parameter(torch.empty(0, HORIZON * WIDTH), requires_grad=False)
        self.tags = ()

    def __len__(self):
        return len(self.tags)

    def extra_repr(self):
        return f"rank={len(self)}, capacity={self.limit}"

    def replace(self, keys, payload, tags):
        if (
            keys.shape != (len(tags), ADDRESS)
            or payload.shape != (len(tags), HORIZON * WIDTH)
            or len(tags) > self.limit
        ):
            raise ValueError("invalid factor layout")
        self.down = nn.Parameter(keys.detach(), requires_grad=False)
        self.up = nn.Parameter(payload.detach(), requires_grad=False)
        self.tags = tuple(tags)

    @torch.no_grad()
    def remove(self, indices):
        remove = set(indices)
        if not remove:
            return
        keep = [i for i in range(len(self)) if i not in remove]
        self.replace(self.down[keep], self.up[keep], [self.tags[i] for i in keep])

    def nearest(self, key):
        if not len(self):
            return None
        sim, idx = (self.down @ key).max(0)
        return int(idx) if float(sim) > 0.979 else None

    @torch.no_grad()
    def update(self, key, payload, tag, rate=1.0):
        idx = self.nearest(key)
        if idx is not None:
            # A rank-one delta corrects the prediction for this address.
            self.up[idx].add_(rate * (payload - self.up[idx]))
            tags = list(self.tags)
            tags[idx] = tag
            self.tags = tuple(tags)
            return
        if len(self) >= self.limit:
            victim = min(
                range(len(self)),
                key=lambda i: (self.tags[i].last, self.tags[i].days, self.tags[i].certainty),
            )
            self.remove([victim])
        self.replace(
            torch.cat((self.down, key[None])), torch.cat((self.up, payload[None])), (*self.tags, tag)
        )

    def read(self, key, day, slow):
        if not len(self):
            return None
        similarities = self.down @ key
        # High selectivity prevents a similar noun or a shared subject under
        # another relation from becoming a substitute for missing evidence.
        strength = similarities.new_tensor([reliability(t, day, slow) for t in self.tags])
        activity = torch.exp((similarities.clamp(max=1) - 1) * 90) * strength
        confidence, index = activity.max(0)
        if float(confidence) < 0.26:
            return None
        mix = activity.pow(3)
        vec = (mix / mix.sum()) @ self.up
        primary = self.tags[int(index)]
        return Recall(vec.view(HORIZON, WIDTH), float(confidence), primary.support, slow)


def reliability(tag, day, slow):
    if day < tag.last:
        raise ValueError("a future observation cannot support a past answer")
    # Half lives in days. Repetition within one day never adds distinct days.
    half_life = 45.0 if slow else 3.0 + min(tag.days - 1, 3) * 1.5
    return tag.certainty * exp(-log(2) * (day - tag.last) / half_life)


class LexicalProjection(nn.Module):
    """One fixed subword basis, shared by every experience and query."""

    def __init__(self, tokenizer, eos, seed=382749):
        super().__init__()
        self.tokenizer = tokenizer
        self.eos = eos
        generator = torch.Generator().manual_seed(seed)
        self.register_buffer(
            "symbols", F.normalize(torch.randn(tokenizer.vocab_size, WIDTH, generator=generator), dim=-1)
        )
        self.register_buffer(
            "relations", F.normalize(torch.randn(len(FIELDS), WIDTH, generator=generator), dim=-1)
        )
        self.register_buffer(
            "positions", torch.randint(0, 2, (32, WIDTH), generator=generator).float() * 2 - 1
        )
        self.register_buffer("empty", F.normalize(torch.randn(WIDTH, generator=generator), dim=0))

    def ids(self, word):
        return self.tokenizer.encode(word, allow_special=False)

    def cue(self, word):
        if not word:
            return self.empty
        ids = self.ids(word)
        if not ids or len(ids) > len(self.positions):
            raise ValueError("cue exceeds address width")
        return F.normalize((self.symbols[ids] * self.positions[: len(ids)]).sum(0), dim=0)

    def address(self, p):
        return F.normalize(
            torch.cat(
                (self.relations[FIELDS.index(p.field)], self.cue(p.subject), self.cue(p.condition))
            ),
            dim=0,
        )

    def lexical(self, word):
        tokens = self.ids(word)
        if not tokens or len(tokens) >= HORIZON:
            return None
        return self.symbols[tokens + [self.eos] * (HORIZON - len(tokens))].flatten()

    def forward(self, recall):
        return F.normalize(recall.projection, dim=-1) @ self.symbols.T


class ExperienceAdapter(nn.Module):
    """Two speeds of online learning; a conflicting write invalidates the older association."""

    def __init__(self, reader, codebook, short=32, long=96):
        super().__init__()
        self.reader = reader
        self.codebook = codebook
        self.recent = FastFactors(short)
        self.durable = FastFactors(long)
        self.day = -1
        self.turn = 0

    @property
    def dynamic_parameters(self):
        return sum(p.numel() for bank in (self.recent, self.durable) for p in bank.parameters())

    def advance(self, day):
        if not isinstance(day, int) or day < self.day or day < 0:
            raise ValueError("observations must be chronological")
        for bank, slow in ((self.recent, False), (self.durable, True)):
            bank.remove(i for i, t in enumerate(bank.tags) if reliability(t, day, slow) < 0.08)
        self.day = day

    @torch.no_grad()
    def observe(self, text, day, turn):
        if type(turn) is not int or turn <= self.turn:
            raise ValueError("events must advance the turn")
        self.advance(day)
        self.turn = turn
        changed = 0
        for p in self.reader.propose(text):
            if p.operation != "write" or p.confidence < 0.76:
                continue
            value = self.codebook.lexical(p.value)
            if value is None:
                continue
            key = self.codebook.address(p)
            last = None
            for bank in (self.recent, self.durable):
                index = bank.nearest(key)
                if index is None:
                    continue
                agreement = F.cosine_similarity(
                    bank.up[index].view(HORIZON, WIDTH), value.view(HORIZON, WIDTH), dim=1
                ).min()
                if float(agreement) < 0.90:
                    bank.remove([index])
                elif last is None or bank.tags[index].last > last.last:
                    last = bank.tags[index]
            if last is None:
                tag = Lineage(day, day, 1, (turn,), p.confidence)
            else:
                distinct = int(day != last.last)
                support = (*last.support[-7:], turn) if distinct else last.support
                tag = Lineage(
                    last.first, day, last.days + distinct, support, min(p.confidence, last.certainty)
                )
            self.recent.update(key, value, tag)
            if tag.days >= 3 and tag.last - tag.first >= 4:
                self.durable.update(key, value, tag, rate=0.3)
            changed += 1
        return changed

    @torch.no_grad()
    def recall(self, text, day, *, without=""):
        self.advance(day)
        proposals = self.reader.propose(text)
        if len(proposals) != 1:
            return None
        p = proposals[0]
        if p.operation != "read" or p.confidence < 0.76:
            return None
        key = self.codebook.address(p)
        if without == "subject":
            key = key.clone()
            key[WIDTH:] = 0
        if without not in ("recent", "all"):
            fast = self.recent.read(key, day, False)
            if fast is not None:
                return fast
        if without not in ("durable", "all"):
            return self.durable.read(key, day, True)
        return None


@contextmanager
def projected_head(model, codebook, recall, *, gain=64.0):
    """Install the local low-rank residual for one isolated greedy decode.

    Only used on a private model instance. Each causal forward advances one
    position. A caller sharing a model across threads must serialize access.
    """
    if recall is None:
        yield
        return
    bias = codebook(recall) * gain * min(1.0, recall.confidence * 1.5)
    if bias.shape[1] != model.lm_head.weight.shape[0]:
        raise ValueError("vocabulary mismatch")
    index = 0

    def residual(module, inputs, logits):
        nonlocal index
        if logits.ndim != 3 or logits.shape[0] != 1 or index >= len(bias):
            raise ValueError("expected one bounded causal episode")
        answer = logits.clone()
        answer[0, -1] += bias[index].to(answer)
        index += 1
        return answer

    handle = model.lm_head.register_forward_hook(residual)
    try:
        yield
    finally:
        handle.remove()
