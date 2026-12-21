"""N1 parallel neural heads for role changes, speaker references and brief answers."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .dialogue_state import MAX_NAME
from .theatre_model import SceneEncoder
from .timeline import batch_text, decode, segment_indices

DIRECTION = ("plain", "cat", "knight", "villain", "named", "exit", "stay")
SUBJECT = ("none", "peer", "self", "other")
CLEAR = ("none", "peer", "self")


@dataclass(frozen=True)
class Person:
    direction: str
    question: str
    concise: bool
    names: tuple[torch.Tensor, ...]
    wipe: str
    certainty: tuple[float, ...]


class PointOfView(SceneEncoder):
    def __init__(self):
        super().__init__(())
        d = self.config.d_model
        del self.pool, self.name, self.label
        self.reduce = nn.Sequential(nn.Linear(3 * d, d * 2), nn.SiLU(), nn.LayerNorm(d * 2))
        self.address = nn.Linear(d * 2, 3)
        self.attend = nn.Linear(d * 2, 8)
        self.read = nn.Sequential(
            nn.Linear(d * 16, d * 3),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(d * 3, len(DIRECTION) + len(SUBJECT) + len(CLEAR) + 2 + 3),
        )

    def forward(self, ids, lengths):
        from .model import NatlifeModel

        b, t = ids.shape
        pos = torch.arange(t, device=ids.device)[None].expand(b, t)
        mask = pos >= lengths[:, None]
        back = (lengths[:, None] - pos - 1).clamp_min(0)
        reversed_ids = ids.gather(1, back).masked_fill(mask, 0)
        out = NatlifeModel.forward(self, torch.cat((ids, reversed_ids)), project_logits=False)
        f, r = out["hidden"].chunk(2, 0)
        r = r.gather(1, back[:, :, None].expand(b, t, self.config.d_model))
        x = self.reduce(torch.cat([f, r, self.tok_emb(ids)], -1))
        tag = self.address(x).masked_fill((ids < 8)[:, :, None], -100.0).transpose(1, 2)
        focus = self.attend(x).masked_fill(mask[:, :, None], -100.0).transpose(1, 2).softmax(-1)
        read = self.read((focus @ x).flatten(1))
        fields = read.split((len(DIRECTION), len(SUBJECT), len(CLEAR), 2, 3), -1)
        return *fields, tag, out["aux_loss"]

    @classmethod
    def load(cls, name="n1_viewpoint"):
        from .neural_dialogue import restore

        ck = restore(name)
        if ck["labels"] != (DIRECTION, SUBJECT, CLEAR):
            raise ValueError("inconsistent point of view")
        net = cls()
        net.load_state_dict(ck["model"])
        return net.eval()

    @torch.inference_mode()
    def perceive(self, text):
        ids, lengths = batch_text([text])
        direction, question, clear, short, flags, span, _ = self(ids, lengths)
        values = []
        for j, k in enumerate(flags[0].sigmoid().tolist()):
            candidate = F.pad(ids, (0, 1)).gather(1, segment_indices(span[:, j], MAX_NAME))
            try:
                word = decode([i for i in candidate[0].tolist() if i >= 8])
            except ValueError:
                word = ""
            if k < 0.62 or not word or word not in text:
                candidate = torch.zeros_like(candidate)
            values.append(candidate)
        fields = tuple(p.softmax(-1).max(1) for p in (direction, question, clear, short))
        result = tuple(int(i) for w, i in fields)
        conf = tuple(float(w) for w, i in fields)
        return Person(
            DIRECTION[result[0]] if conf[0] > 0.68 else "plain",
            SUBJECT[result[1]] if conf[1] > 0.63 else "none",
            bool(result[3]),
            tuple(values),
            CLEAR[result[2]] if conf[2] > 0.75 else "none",
            conf,
        )
