"""Project the model's own utterances to short-lived communicative acts.

The page, prompt, and user words are not features. The same head sees both
a composition and the outputs of the other dialogue decoders.
"""

import torch
from torch import nn

from .neural_dialogue import restore

NAME = "n1_impulse_novelty"
ACTS = (
    "other",
    "company",
    "listen",
    "permission",
    "feeling",
    "concern",
    "small",
    "story",
    "detail",
    "celebrate",
    "share",
    "choice",
    "scene",
    "empathy",
    "ask",
    "revisit",
)


def units(text):
    for n in (1, 2):
        for i in range(len(text) - n + 1):
            yield text[i : i + n]


class Novelty(nn.Module):
    def __init__(self, alphabet):
        super().__init__()
        self.vocab = {s: i for i, s in enumerate(alphabet)}
        self.project = nn.Sequential(
            nn.Dropout(0.22), nn.Linear(len(alphabet), 64), nn.SiLU(), nn.Linear(64, len(ACTS))
        )

    @classmethod
    def load(cls):
        data = restore(NAME)
        if data["acts"] != ACTS:
            raise ValueError("incompatible speech acts")
        m = cls(data["alphabet"])
        m.load_state_dict(data["model"])
        return m.eval()

    def encode(self, texts):
        x = torch.zeros(len(texts), len(self.vocab))
        for i, t in enumerate(texts):
            idx = [self.vocab[k] for k in units(t) if k in self.vocab]
            if idx:
                x[i, idx] = 1.0
        return x

    def forward(self, x):
        return self.project(x)

    @torch.inference_mode()
    def trace(self, text):
        return tuple(self(self.encode([text])).softmax(-1)[0].tolist())

    @torch.inference_mode()
    def select(self, options, history):
        options = list(dict.fromkeys(t for t in options if t))
        if not options:
            return ""
        if not history:
            return options[0]
        pred = self(self.encode(options)).softmax(-1)
        overlap = (pred @ torch.tensor(history).T).amax(1)
        # Keep decoder preference among comparably fresh acts. If confident
        # that every available act has already been used, yield the floor.
        i = int((overlap + torch.arange(len(options)) * 0.04).argmin())
        return options[i] if overlap[i] < 0.66 else ""
