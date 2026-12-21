"""Encode a statement once. Learn two grounded mentions and the relation or query between them."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .dialogue_state import CONFIG
from .model import NatlifeModel
from .timeline import batch_text, decode, segment_indices

EDGES = ("container", "located", "carrier", "type", "use", "trait")
QUESTIONS = ("where", "original", "keeper", "kind", "purpose", "property", "direct")
LABELS = ("plain", "introduce", *EDGES, *QUESTIONS)
WIDTH = 8


@dataclass(frozen=True)
class Reading:
    act: str
    subject: str
    value: str
    confidence: float
    strength: float


class GrowthEncoder(NatlifeModel):
    def __init__(self):
        super().__init__(CONFIG)
        d = CONFIG.d_model
        self.state_adapter.requires_grad_(False)
        self.project_word = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.SiLU(), nn.LayerNorm(2 * d))
        self.address = nn.Linear(2 * d, 5)
        self.summary = nn.Sequential(nn.Linear(10 * d, 3 * d), nn.SiLU(), nn.LayerNorm(3 * d))
        self.tagger = nn.Sequential(nn.Linear(5 * d, 2 * d), nn.SiLU(), nn.Linear(2 * d, 2))
        self.label = nn.Linear(3 * d, len(LABELS))
        self.salience = nn.Linear(3 * d, 1)

    def forward(self, ids, lengths):
        b, t = ids.shape
        idx = torch.arange(t, device=ids.device)[None].expand_as(ids)
        inverse = (lengths[:, None] - 1 - idx).clamp_min(0)
        rev = ids.gather(1, inverse).masked_fill(idx >= lengths[:, None], 0)
        result = super().forward(torch.cat([ids, rev]), project_logits=False)
        a, bwd = result["hidden"].chunk(2, 0)
        combined = self.project_word(torch.cat((a, bwd.gather(1, inverse[:, :, None].expand_as(a))), -1))
        logits = self.address(combined).masked_fill((idx >= lengths[:, None])[:, :, None], -1e4)
        summary = self.summary((logits.transpose(1, 2).softmax(-1) @ combined).flatten(1))
        spans = self.tagger(torch.cat((combined, summary[:, None].expand(-1, t, -1)), dim=-1))
        return (
            self.label(summary),
            spans.masked_fill((ids < 8)[:, :, None], -100),
            self.salience(summary)[:, 0],
            result["aux_loss"],
        )

    @classmethod
    def load(cls, name="n1_growth"):
        from .neural_dialogue import restore

        weights = restore(name)
        if weights["labels"] != LABELS:
            raise ValueError("invalid relation model")
        net = cls()
        net.load_state_dict(weights["model"])
        return net.eval()

    @torch.inference_mode()
    def parse(self, texts):
        ids, lens = batch_text(texts)
        logits, scores, important, _ = self(ids, lens)
        prob, acts = logits.softmax(-1).max(-1)
        ids = F.pad(ids, (0, 1))
        entities = [ids.gather(1, segment_indices(x, WIDTH)) for x in scores.unbind(-1)]
        out = []
        for i, text in enumerate(texts):
            act = LABELS[int(acts[i])]
            pieces = []
            for slot in entities:
                try:
                    word = decode([k for k in slot[i].tolist() if k >= 8])
                except ValueError:
                    word = ""
                pieces.append(word if word in text else "")
            first, second = pieces
            # A bad span cannot create a novel fact or a self-loop.
            if not first or act in EDGES and (not second or first == second):
                act = "plain"
            out.append(
                Reading(
                    act,
                    first,
                    second if act in EDGES else "",
                    float(prob[i]),
                    float(important[i].sigmoid()),
                )
            )
        return out
