"""A learned, fixed-vocabulary renderer for the social memory, without a dialogue lookup."""

import torch
from torch import nn
from torch.nn import functional as F

from .affective_memory import ACTS, FEELINGS, N
from .neural_dialogue import restore

END = 1
VARIANTS = 3


class AffectiveVoice(nn.Module):
    def __init__(self, alphabet, width):
        super().__init__()
        self.alphabet = tuple(alphabet)
        self.width = width
        self.project = nn.Sequential(
            nn.Linear(len(ACTS) + N * 2 + VARIANTS + 1, 144), nn.SiLU(), nn.Linear(144, 144)
        )
        self.embed = nn.Embedding(width, 144)
        self.words = nn.Sequential(
            nn.Linear(144, 192),
            nn.SiLU(),
            nn.Linear(192, 112),
            nn.SiLU(),
            nn.Linear(112, len(alphabet) + 2),
        )

    @classmethod
    def load(cls, name="n1_affective_voice"):
        ck = restore(name)
        if ck["labels"] != (ACTS, FEELINGS, VARIANTS):
            raise ValueError("invalid renderer frame")
        model = cls(ck["alphabet"], ck["width"])
        model.load_state_dict(ck["model"])
        return model.eval()

    def forward(self, frame):
        act, user, peer, style = frame.unbind(1)
        x = torch.cat(
            (
                F.one_hot(act, len(ACTS)),
                F.one_hot(user, N),
                F.one_hot(peer, N),
                F.one_hot(style, VARIANTS),
                (user == peer)[:, None],
            ),
            1,
        ).float()
        return self.words(F.silu(self.project(x)[:, None] + self.embed.weight[None]))

    @torch.inference_mode()
    def speak(self, action, user, peer, variant):
        code = [ACTS.index(action), FEELINGS.index(user), FEELINGS.index(peer), variant % VARIANTS]
        dist = self(torch.tensor([code]))[0].softmax(-1)
        quality, sequence = dist.max(-1)
        row = sequence.tolist()
        if END not in row:
            return ""
        n = row.index(END)
        if not n or 0 in row[:n] or quality[: n + 1].min() < 0.65:
            return ""
        return "".join(self.alphabet[i - 2] for i in row[:n])
