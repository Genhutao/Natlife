"""Learn speaker, current mood and the conversational request as distinct variables."""

from dataclasses import dataclass

import torch
from torch import nn

from .dialogue_state import MOODS
from .model import NatlifeModel
from .theatre_model import SceneEncoder
from .timeline import batch_text

INTENTS = (
    "plain",
    "listen",
    "advice",
    "silence",
    "deny",
    "companion",
    "self_feel",
    "affection",
    "understand",
    "see",
    "correct",
    "binary",
)
OWNERS = ("self", "other", "fiction", "unknown")
LABELS = (MOODS, INTENTS, OWNERS)


@dataclass(frozen=True)
class StanceRead:
    mood: str
    intent: str
    owner: str
    confidence: tuple[float, float, float]


class Empathy(SceneEncoder):
    """Shared bidirectional context and a separate mixture over expressive cues."""

    def __init__(self):
        super().__init__(())
        d = self.config.d_model
        del self.pool, self.name, self.label
        self.reduce = nn.Sequential(nn.Linear(3 * d, 2 * d), nn.SiLU(), nn.LayerNorm(2 * d))
        self.attend = nn.Linear(d * 2, 8)
        self.interpret = nn.Sequential(
            nn.Linear(d * 16, 3 * d), nn.SiLU(), nn.LayerNorm(3 * d), nn.Dropout(0.10)
        )
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(d * 3, 2 * d), nn.SiLU(), nn.Linear(d * 2, 2 * d)) for _ in range(4)
        )
        self.choose = nn.Linear(d * 3, len(self.experts) * 3)
        self.label = nn.ModuleList(nn.Linear(d * 5, len(labels)) for labels in LABELS)

    def forward(self, ids, lengths, ablate=""):
        b, t = ids.shape
        pos = torch.arange(t, device=ids.device)[None].expand(b, t)
        mask = pos >= lengths[:, None]
        back = (lengths[:, None] - pos - 1).clamp_min(0)
        reversed_ids = ids.gather(1, back).masked_fill(mask, 0)
        out = NatlifeModel.forward(self, torch.cat((ids, reversed_ids)), project_logits=False)
        f, r = out["hidden"].chunk(2, 0)
        r = r.gather(1, back[:, :, None].expand(b, t, self.config.d_model))
        if ablate == "future":
            r = r * 0
        x = self.reduce(torch.cat([f, r, self.tok_emb(ids)], -1))
        scores = self.attend(x).transpose(1, 2)
        if ablate == "focus":
            scores = scores * 0
        weights = scores.masked_fill(mask[:, None], -100.0).softmax(-1)
        z = self.interpret((weights @ x).flatten(1))
        routes = self.choose(z).reshape(b, 3, -1).softmax(-1)
        if ablate == "mix":
            routes = torch.ones_like(routes) / len(self.experts)
        mixture = routes @ torch.stack([m(z) for m in self.experts], dim=1)
        values = [head(torch.cat([z, mixture[:, i]], -1)) for i, head in enumerate(self.label)]
        return (*values, routes, out["aux_loss"])

    @classmethod
    def load(cls, name="n1_stance"):
        from .neural_dialogue import restore

        data = restore(name)
        if data["labels"] != LABELS:
            raise ValueError("unsupported stance readout")
        net = cls()
        net.load_state_dict(data["model"])
        return net.eval()

    @torch.inference_mode()
    def sense(self, text):
        values = self(*batch_text([text]))[:3]
        picks = [v.softmax(-1).max(-1) for v in values]
        labels = [names[int(i)] for names, (_, i) in zip(LABELS, picks, strict=True)]
        return StanceRead(*labels, tuple(float(p) for p, _ in picks))
