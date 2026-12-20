"""Session-local, differentiable temporal fast weights for N1, with an auditable source tag."""

from dataclasses import dataclass
from datetime import date

import torch
from torch import nn
from torch.nn import functional as F

from .concept_train import CONFIG, ROOT, pack, tokenizer
from .continual import digest
from .episode_encoder import EpisodeEncoder

BITS = 20
DAYS = 32


class Retention(nn.Module):
    """Fit recall strength to the target forgetting curves in retention_train."""

    def __init__(self):
        super().__init__()
        self.rate = nn.Parameter(torch.tensor([-1.7, -3.8]))
        self.calibration = nn.Linear(3, 1)

    def decay(self, gap):
        return torch.exp(-F.softplus(self.rate) * gap)

    def score(self, strength, match, cued):
        x = torch.stack([strength, match * cued, cued], dim=-1)
        return self.calibration(x).squeeze(-1)


class CueRetention(Retention):
    def __init__(self):
        super().__init__()
        self.calibration = nn.Sequential(nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, 1))


@dataclass(frozen=True)
class State:
    weights: torch.Tensor
    day: date
    count: int


class EpisodicMemory(nn.Module):
    """Two trainable decay scales, each with 32 age offsets and three learned event addresses."""

    def __init__(self, encoder, retention):
        super().__init__()
        self.encoder = encoder
        self.retention = retention
        self.d = encoder.config.d_model

    def empty(self, day):
        # Weights map an address to a value, cue vector, scalar reliability and binary provenance.
        w = self.encoder.tok_emb.weight.new_zeros((2, DAYS, 3, self.d * 5 + 1 + BITS))
        return State(w, day, 0)

    def advance(self, state, day, no_decay=False):
        gap = (day - state.day).days
        if gap < 0:
            raise ValueError("observations must be chronological")
        w = state.weights
        if gap >= DAYS:
            return torch.zeros_like(w)
        if not gap:
            return w
        shifted = torch.cat([torch.zeros_like(w[:, :gap]), w[:, :-gap]], dim=1)
        if no_decay:
            return shifted
        return shifted * self.retention.decay(gap)[:, None, None, None]

    def write(self, state, day, event, *, no_salience=False, no_decay=False):
        if state.count >= 2**BITS - 1:
            raise OverflowError("source tag capacity exceeded")
        w = self.advance(state, day, no_decay)
        apply, vivid, has_cue = event.flags[0].sigmoid().unbind()
        if no_salience:
            vivid = vivid * 0
        channel = torch.stack([1 - vivid, vivid])
        key = F.normalize(event.slot[0].softmax(-1), dim=0)
        tag = torch.arange(BITS, device=w.device)
        source = ((state.count + 1) >> tag) & 1
        target = torch.cat(
            [event.item[0], event.cue[0] * has_cue, apply.new_ones(1), 2 * source.to(w.dtype) - 1]
        )
        # Delta rule. Subtract the current prediction to correct both timescales on a new observation.
        predicted = key @ w[:, 0]
        difference = channel[:, None] * target - predicted
        revised = w[:, 0] + apply * key[None, :, None] * difference[:, None, :]
        return State(torch.cat([revised[:, None], w[:, 1:]], 1), day, state.count + 1)

    def read(self, state, day, event, *, no_cue=False, no_decay=False):
        w = self.advance(state, day, no_decay).sum(0)
        key = F.normalize(event.slot[0].softmax(-1), dim=0)
        # Each offset competes on its learned day and companion evidence.
        rows = key @ w
        vals, cues, strength, tags = torch.split(rows, [4 * self.d, self.d, 1, BITS], dim=-1)
        strength = strength[:, 0].clamp(0, 1)
        match = (F.normalize(cues, dim=-1) @ event.cue[0]).clamp(-1, 1)
        cued = event.flags[0, 2].sigmoid().expand_as(match)
        if no_cue:
            cued = torch.zeros_like(cued)
        confidence = self.retention.score(strength, match, cued)
        offsets = event.age[0].softmax(-1)
        # Both a matching date and adequate evidence are needed. A high cue logit cannot
        # make a low-probability calendar offset a confident answer.
        score = confidence.sigmoid() * (offsets[:-1] + offsets[-1])
        best = score.argmax()
        payload = vals[best].view(4, self.d)
        valid = payload.norm(dim=-1) > 0.5 * strength[best].clamp_min(1e-5)
        word = F.linear(
            F.normalize(payload[valid], dim=-1), F.normalize(self.encoder.tok_emb.weight, dim=-1)
        )
        source = ((tags[best] > 0).long() * (1 << torch.arange(BITS, device=w.device))).sum()
        return word, score[best], source, best


def load_memory():
    base = ROOT / "adapters" / "n1_episode.pt"
    p = ROOT / "adapters" / "n1_retention.pt"
    e = EpisodeEncoder(CONFIG)
    e.load_state_dict(torch.load(base, map_location="cpu", weights_only=True)["model"])
    r = Retention()
    checkpoint = torch.load(p, map_location="cpu", weights_only=True)
    if checkpoint["parent_sha256"] != digest(base):
        raise ValueError("wrong episode encoder")
    r.load_state_dict(checkpoint["model"])
    return EpisodicMemory(e, r).eval()


class Diary:
    """Physical day is the only metadata passed by the caller."""

    def __init__(self, model):
        self.model = model
        self.state = None

    @torch.no_grad()
    def record(self, text, day, **options):
        event = self.model.encoder.event(*pack([text]))
        self.state = self.model.write(self.state or self.model.empty(day), day, event, **options)

    @torch.no_grad()
    def recall(self, text, day, **options):
        event = self.model.encoder.event(*pack([text]))
        word, p, source, offset = self.model.read(
            self.state or self.model.empty(day), day, event, **options
        )
        ok = bool(p >= 0.5 and source > 0 and word.size(0) > 0)
        return dict(
            token=tokenizer().decode(word.argmax(-1).tolist()) if ok else None,
            source=int(source) if ok else None,
            age=int(offset) if ok else None,
            score=round(float(p), 4),
        )
