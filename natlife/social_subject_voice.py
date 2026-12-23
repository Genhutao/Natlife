"""Character projection for a bounded set of social intentions."""

import torch
from torch import nn

from .neural_dialogue import restore
from .social_subject_model import RESPONSES

N = 4
NAME = "n1_social_subject_voice"


class Utterance(nn.Module):
    def __init__(self, letters, width):
        super().__init__()
        self.letters = tuple(letters)
        self.semantic = nn.Embedding(len(RESPONSES), 128)
        self.variant = nn.Embedding(N, 128)
        self.pos = nn.Embedding(width, 128)
        self.predict = nn.Sequential(
            nn.Linear(128, 192),
            nn.SiLU(),
            nn.Linear(192, 192),
            nn.SiLU(),
            nn.Linear(192, len(self.letters) + 2),
        )

    def forward(self, ids):
        meaning = self.semantic(ids[:, 0]) + self.variant(ids[:, 1])
        return self.predict(meaning[:, None, :] + self.pos.weight[None])

    @classmethod
    def load(cls):
        ck = restore(NAME)
        if ck["actions"] != RESPONSES or ck["variants"] != N:
            raise ValueError("utterance layout changed")
        net = cls(ck["letters"], ck["width"])
        net.load_state_dict(ck["model"])
        return net.eval()

    @torch.inference_mode()
    def say(self, action, index):
        x = torch.tensor([[RESPONSES.index(action), index % N]])
        prob, sym = self(x)[0].softmax(-1).max(1)
        values = sym.tolist()
        if 1 not in values:
            return ""
        stop = values.index(1)
        if not stop or 0 in values[:stop] or float(prob[: stop + 1].min()) < 0.75:
            return ""
        return "".join(self.letters[k - 2] for k in values[:stop])
