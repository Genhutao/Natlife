"""Join date-addressed fast weights without decoding stored text to search for clues."""

from dataclasses import dataclass
from datetime import date

import torch
from torch import nn
from torch.nn import functional as F

from .concept_train import ROOT
from .link_model import LinkEncoder, LinkMixture
from .timeline import (
    BITS,
    DAYS,
    PEER,
    UNSPECIFIED,
    WIDTH,
    batch_text,
    decode,
)


class EvidenceReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.match = nn.Sequential(
            nn.Linear(7, 32), nn.SiLU(), nn.Linear(32, 24), nn.SiLU(), nn.Linear(24, 1)
        )
        self.abstain = nn.Sequential(nn.Linear(3, 16), nn.SiLU(), nn.Linear(16, 1))

    def forward(self, features):
        score = self.match(features).squeeze(-1)
        best = score.topk(2, dim=-1).values
        summary = torch.cat((best, best[:, :1] - best[:, 1:]), 1)
        none = self.abstain(summary)
        return torch.cat((score, none), 1)


@dataclass(frozen=True)
class Pending:
    target: torch.Tensor
    ages: torch.Tensor
    day: date
    turn: int
    anchor: torch.Tensor | None = None
    item: torch.Tensor | None = None
    peer: torch.Tensor | None = None

    def advance(self, day):
        gap = (day - self.day).days
        if gap < 0:
            raise ValueError("query timestamp moved backwards")
        if gap >= DAYS:
            return torch.zeros_like(self.ages)
        return torch.cat([self.ages.new_zeros(gap), self.ages[: DAYS - gap]])


class AssociativeRecall(nn.Module):
    def __init__(self, encoder, readout):
        super().__init__()
        self.encoder = encoder
        self.readout = readout

    def parse(self, text):
        device = self.encoder.tok_emb.weight.device
        return self.encoder(*batch_text([text], device))[0].row(0)

    def query(self, features, pending, day, turn):
        op = int(features.kind.argmax())
        if op not in {1, 2, 3}:
            return None
        if op == 1:
            target = features.target.softmax(0)
            return Pending(
                target,
                target.new_ones(DAYS),
                day,
                turn,
                features.key.softmax(0),
                features.value,
                features.peer,
            )
        if pending is None:
            return None
        # A follow-up only supplies missing evidence; the target is inherited.
        peer = features.peer if features.peer.square().sum() > 0.5 else pending.peer
        anchor = features.key.softmax(0) if op == 3 else pending.anchor
        item = features.value if op == 3 else pending.item
        return Pending(pending.target, pending.advance(day), day, pending.turn, anchor, item, peer)

    @staticmethod
    def pending(obs, day, turn):
        distribution = obs.age.softmax(0)
        return Pending(
            obs.slot.softmax(0),
            distribution[:DAYS] + distribution[UNSPECIFIED],
            day,
            turn,
            peer=obs.peer,
        )

    @staticmethod
    def project(w, address, d):
        mat = address @ w
        content, peer, mass, source = mat.split([WIDTH * d, PEER * d, 1, BITS], dim=-1)
        return content, peer, mass[:, 0].clamp(0, 1), source

    def inspect(self, calendar, state, day, request):
        w = calendar.advance(state, day).sum(0)
        d = calendar.d
        target = self.project(w, request.target, d)
        cue = target if request.anchor is None else self.project(w, request.anchor, d)
        value, person, visible, _ = cue

        def similarity(stored, hint):
            if hint is None:
                return visible.new_zeros(DAYS), visible.new_zeros(DAYS)
            check = hint.flatten()
            has = (check.square().sum() > 0.5).to(stored.dtype).expand_as(visible)
            return (F.normalize(stored, dim=1, eps=1.0e-5) * F.normalize(check, dim=0, eps=1.0e-5)).sum(
                -1
            ).clamp(-1, 1), has

        value_score, has_item = similarity(value, request.item)
        peer_score, has_peer = similarity(person, request.peer)
        feature = torch.stack(
            [visible, target[2], value_score, has_item, peer_score, has_peer, request.advance(day)], 1
        )
        scores = self.readout(feature[None])[0]
        return scores, cue, target, feature

    @torch.inference_mode()
    def recall(self, session, request, day):
        empty = dict(token=None, source=None, sources=[], age=None, score=0.0)
        if session.state is None or request is None:
            return empty
        model = session.model
        state = session.state
        logits, cue, target, _ = self.inspect(model, state, day, request)
        probability = logits.softmax(0)
        selected = int(probability.argmax())
        if selected == DAYS or float(probability[selected]) < 0.5:
            return empty

        def source(trace):
            bits = trace[3][selected] > 0
            return sum((int(b) << i) for i, b in enumerate(bits.tolist()))

        origin = source(cue)
        last = source(target)
        if not (0 < origin <= state.count and 0 < last <= state.count):
            return empty
        payload = target[0][selected].view(WIDTH, model.d)
        valid = payload.norm(dim=-1) > 0.5 * target[2][selected].clamp_min(1.0e-5)
        scores = F.linear(
            F.normalize(payload, dim=-1), F.normalize(model.encoder.tok_emb.weight, dim=-1)
        )
        if not valid.any():
            return empty
        try:
            token = decode(scores.argmax(-1)[valid].tolist())
        except ValueError:
            return empty
        if not token:
            return empty
        return dict(
            token=token,
            source=last,
            sources=list(dict.fromkeys([origin, last])),
            age=selected,
            score=round(float(probability[selected]), 4),
        )


def load_association(calendar, *, match="n1_link_match", encoder_name="n1_link"):
    base = ROOT / "adapters"
    mixed = encoder_name == "n1_bond"
    if mixed:
        encoder_name = "n1_focused_link"
    data = torch.load(base / (encoder_name + ".pt"), map_location="cpu", weights_only=True)
    encoder = LinkEncoder(data["model"]["kind.2.bias"].numel())
    encoder.load_state_dict(data["model"])
    if mixed:
        specialist = LinkEncoder(6)
        specialist.load_state_dict(
            torch.load(base / "n1_calendar_route.pt", map_location="cpu", weights_only=True)["model"]
        )
        encoder = LinkMixture(encoder, specialist)
    if not torch.equal(calendar.encoder.tok_emb.weight, encoder.tok_emb.weight):
        raise ValueError("unaligned query embeddings")
    readout = EvidenceReadout()
    readout.load_state_dict(
        torch.load(base / (match + ".pt"), map_location="cpu", weights_only=True)["model"]
    )
    return AssociativeRecall(encoder, readout).eval()
