"""Recognize stance toward the current request separately from the actual task."""

import torch
from torch import nn

from .expression import Reader, encode
from .neural_dialogue import restore

NAME = "n1_response_attitude"
ACTS = (
    "plain",
    "describe",
    "permission",
    "offer",
    "no_result",
    "silent",
    "urgent",
    "play",
    "serious",
    "retry",
    "reason",
    "recall",
    "cancel",
    "interpret",
    "unrelated",
)


class Attitude(Reader):
    def __init__(self):
        super().__init__()
        del self.tags
        self.sense[-1] = nn.Linear(128, len(ACTS))

    def forward(self, x):
        mask = x.ne(0).float().unsqueeze(1)
        z = self.emb(x).transpose(1, 2)
        for layer in self.convs:
            z = (z + self.drop(torch.nn.functional.silu(layer(z)))) * mask
        v = torch.cat((z.amax(-1), z.sum(-1) / mask.sum(-1).clamp_min(1)), 1)
        return self.sense(v)

    @classmethod
    def load(cls, name=NAME):
        data = restore(name)
        if data["schema"] != ACTS:
            raise ValueError("stance schema")
        m = cls()
        m.load_state_dict(data["model"])
        return m.eval()

    @torch.inference_mode()
    def read(self, text):
        p, k = self(encode([text]))[0].softmax(0).max(0)
        return ACTS[int(k)], float(p)
