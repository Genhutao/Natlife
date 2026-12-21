"""N1 focus. Distinguish a fresh question, a return to the prior question and an implicit subject."""

from dataclasses import dataclass

import torch
from torch import nn

from .dialogue_state import CONFIG
from .growth_language import QUESTIONS
from .model import NatlifeModel
from .neural_dialogue import restore
from .timeline import batch_text

TOPICS = (
    "pass",
    "interests",
    "aspiration",
    "ability",
    "limits",
    "definition",
    "clarify",
    "repeat",
    "brief",
    "hesitation",
    "affection",
    "understand",
    "company",
    "about",
    "reciprocal",
    "example",
    "reason",
    "state",
    "continuity",
    "next",
    "rephrase",
    "listening",
    *QUESTIONS,
)
REFERENTS = ("explicit", "recent", "class")


@dataclass(frozen=True)
class Topic:
    name: str
    confidence: float
    referent: str
    strength: float


class Orientation(NatlifeModel):
    def __init__(self):
        super().__init__(CONFIG)
        self.state_adapter.requires_grad_(False)
        d = CONFIG.d_model
        self.reduce = nn.Sequential(nn.Linear(3 * d, 2 * d), nn.SiLU(), nn.LayerNorm(2 * d))
        self.attend = nn.Linear(2 * d, 8)
        self.interpret = nn.Sequential(
            nn.Linear(16 * d, 3 * d), nn.SiLU(), nn.LayerNorm(3 * d), nn.Dropout(0.09)
        )
        self.head = nn.Linear(3 * d, len(TOPICS))
        self.reference = nn.Linear(3 * d, len(REFERENTS))

    def forward(self, ids, lengths):
        t = ids.size(1)
        i = torch.arange(t, device=ids.device)[None, :]
        mask = i >= lengths[:, None]
        inv = (lengths[:, None] - 1 - i).clamp_min(0)
        seq = torch.cat((ids, ids.gather(1, inv).masked_fill(mask, 0)))
        output = super().forward(seq, project_logits=False)
        f, b = output["hidden"].chunk(2, 0)
        h = self.reduce(torch.cat((f, b.gather(1, inv[:, :, None].expand_as(b)), self.tok_emb(ids)), 2))
        att = self.attend(h).masked_fill(mask[:, :, None], -1e4).transpose(1, 2).softmax(-1)
        x = self.interpret((att @ h).flatten(1))
        return self.head(x), self.reference(x), output["aux_loss"]

    @classmethod
    def load(cls, name="n1_orientation"):
        data = restore(name)
        if data["labels"] != (TOPICS, REFERENTS):
            raise ValueError("different focus inventory")
        model = cls()
        model.load_state_dict(data["model"])
        return model.eval()

    @torch.inference_mode()
    def read(self, texts):
        a, b, _ = self(*batch_text(texts))
        p, q = a.softmax(-1).max(-1)
        u, v = b.softmax(-1).max(-1)
        return [
            Topic(TOPICS[int(j)], float(i), REFERENTS[int(k)], float(l))
            for i, j, k, l in zip(p, q, v, u, strict=True)
        ]
