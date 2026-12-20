"""Fast linear weights on a bounded calendar. No text, candidate list, or answer string in state."""

from dataclasses import dataclass
from datetime import date

import torch
from torch import nn
from torch.nn import functional as F

from .concept_train import ROOT
from .fast_episode import CueRetention, Retention
from .timeline import (
    BITS,
    DAYS,
    FIELDS,
    PEER,
    UNSPECIFIED,
    WIDTH,
    TimelineN1,
    batch_text,
    decode,
)


@dataclass(frozen=True)
class Calendar:
    weights: torch.Tensor
    day: date
    count: int


class TimelineMemory(nn.Module):
    def __init__(self, encoder, retention):
        super().__init__()
        self.encoder = encoder
        self.retention = retention
        self.d = encoder.config.d_model

    def empty(self, day):
        size = (WIDTH + PEER) * self.d + 1 + BITS
        return Calendar(self.encoder.tok_emb.weight.new_zeros((2, DAYS, FIELDS, size)), day, 0)

    def advance(self, state, day, no_decay=False):
        gap = (day - state.day).days
        if gap < 0:
            raise ValueError("observations must be supplied in chronological order")
        w = state.weights
        if gap >= DAYS:
            return torch.zeros_like(w)
        if gap == 0:
            return w
        shifted = torch.cat([torch.zeros_like(w[:, :gap]), w[:, :-gap]], dim=1)
        if no_decay:
            return shifted
        return shifted * self.retention.decay(gap)[:, None, None, None]

    def write(self, state, day, event, *, no_salience=False, no_decay=False):
        if state.count >= 2**BITS - 1:
            raise OverflowError("source tag capacity exceeded")
        w = self.advance(state, day, no_decay)
        update, impact, has_peer, _ = event.flags.sigmoid().unbind()
        if no_salience:
            impact = impact * 0
        channels = torch.stack([1 - impact, impact])
        address = event.slot.softmax(-1)
        ages = event.age.softmax(-1)
        age = ages.argmax().clamp_max(DAYS - 1)
        # A late report refers to the original date and is already subject to decay.
        if not no_decay:
            channels = channels * self.retention.decay(age)
        gate = update * ages[age] * address.amax()
        target_index = F.normalize(address, dim=0)
        source = w.new_tensor([((state.count + 1) >> i) & 1 for i in range(BITS)])
        target = torch.cat(
            [
                event.value.flatten(),
                event.peer.flatten() * has_peer,
                gate.new_ones(1),
                2 * source.to(w.dtype) - 1,
            ]
        )
        current = w[:, age]
        error = channels[:, None] * target - target_index @ current
        revised = current + gate * target_index[None, :, None] * error[:, None, :]
        # Never mutate a prior session snapshot.
        result = w.clone()
        result[:, age] = revised
        return Calendar(result, day, state.count + 1)

    def read(self, state, day, event, *, no_cue=False, no_decay=False, internal=False):
        w = self.advance(state, day, no_decay).sum(0)
        address = event.slot.softmax(-1)
        rows = F.normalize(address, dim=0) @ w
        values, cues, strength, tags = rows.split([WIDTH * self.d, PEER * self.d, 1, BITS], dim=-1)
        strength = strength[:, 0].clamp(0, 1)
        # An exact person should be distinguished from another person with a similar name.
        peer = event.peer.flatten()
        scale = strength[:, None].clamp_min(1e-6)
        # An address that contains no participant cannot serve as evidence for any named one.
        stored = cues / scale
        match = (
            (stored / stored.norm(dim=-1, keepdim=True).clamp_min(1.0) * F.normalize(peer, dim=0))
            .sum(-1)
            .clamp(-1, 1)
        )
        cued = event.flags[2].sigmoid().expand_as(match)
        if no_cue:
            cued = torch.zeros_like(cued)
        confidence = self.retention.score(strength, match, cued)
        offsets = event.age.softmax(-1)
        # Combine probabilities. A large cue logit cannot override a mismatched date.
        score = (
            confidence.sigmoid()
            * (offsets[:DAYS] + offsets[UNSPECIFIED])
            * address.amax()
            * (1.0 if internal else event.flags[3].sigmoid())
        )
        best = score.argmax()
        payload = values[best].view(WIDTH, self.d)
        valid = payload.norm(dim=-1) > 0.5 * strength[best].clamp_min(1e-5)
        words = F.linear(F.normalize(payload, dim=-1), F.normalize(self.encoder.tok_emb.weight, dim=-1))
        source = (
            ((tags[best] > 0).to(w.dtype) * w.new_tensor([1 << i for i in range(BITS)])).sum().long()
        )
        return words, valid, score[best], source, best

    def event(self, text):
        device = self.encoder.tok_emb.weight.device
        return self.encoder(*batch_text([text], device))[0].row(0)


def load_timeline(name="n1_contrast"):
    encoder = TimelineN1()
    enc = torch.load(ROOT / "adapters" / (name + ".pt"), map_location="cpu", weights_only=True)
    encoder.load_state_dict(enc["model"])
    version = enc.get("retention", "n1_retention")
    ret = {"n1_retention": Retention, "n1_cue": CueRetention}[version]()
    ret.load_state_dict(
        torch.load(ROOT / "adapters" / (version + ".pt"), map_location="cpu", weights_only=True)["model"]
    )
    model = TimelineMemory(encoder, ret).eval()
    model.retention_name = version
    return model


class Timeline:
    def __init__(self, model):
        self.model = model
        self.state = None

    @torch.no_grad()
    def record(self, text, day, **options):
        self.write(self.model.event(text), day, **options)

    @torch.no_grad()
    def write(self, obs, day, **options):
        self.state = self.model.write(self.state or self.model.empty(day), day, obs, **options)

    @torch.no_grad()
    def predict(self, obs, day, **options):
        scores, valid, p, source, age = self.model.read(
            self.state or self.model.empty(day), day, obs, **options
        )
        text = None
        if p >= 0.5 and self.state is not None and 0 < source <= self.state.count and valid.any():
            try:
                text = decode(scores.argmax(-1)[valid].tolist())
            except ValueError:
                pass
        return dict(
            token=text,
            source=int(source) if text else None,
            age=int(age) if text else None,
            score=round(float(p), 4),
        )

    @torch.no_grad()
    def recall(self, text, day, **options):
        return self.predict(self.model.event(text), day, **options)
