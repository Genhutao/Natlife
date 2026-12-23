"""Compact language head for recalled emotion changes. No prompts at inference."""

import torch
from torch import nn
from torch.nn import functional as F

from .affective_memory import FEELINGS, N
from .affective_voice import END, VARIANTS, AffectiveVoice
from .neural_dialogue import restore

SPEECH = (
    "invite",
    "delta_self",
    "delta_peer",
    "delta_both",
    "prior_self",
    "prior_peer",
    "unknown",
    "no_change",
    "unbound",
)
NAME = "n1_affective_shift_voice"


class ShiftVoice(AffectiveVoice):
    def __init__(self, alphabet, width):
        super().__init__(alphabet, width)
        self.project[0] = nn.Linear(len(SPEECH) + N * 2 + VARIANTS + 1, 144)

    @classmethod
    def load(cls, name=NAME):
        ck = restore(name)
        if ck["labels"] != (SPEECH, FEELINGS, VARIANTS):
            raise ValueError("incompatible temporal voice")
        m = cls(ck["alphabet"], ck["width"])
        m.load_state_dict(ck["model"])
        return m.eval()

    def forward(self, frame):
        a, b, c, d = frame.unbind(1)
        x = torch.cat(
            (
                F.one_hot(a, len(SPEECH)),
                F.one_hot(b, N),
                F.one_hot(c, N),
                F.one_hot(d, VARIANTS),
                (b == c)[:, None],
            ),
            1,
        ).float()
        return self.words(F.silu(self.project(x)[:, None] + self.embed.weight[None]))

    @torch.inference_mode()
    def speak(self, action, old="unknown", current="unknown", variant=0):
        code = torch.tensor(
            [[SPEECH.index(action), FEELINGS.index(old), FEELINGS.index(current), variant % VARIANTS]]
        )
        prob, letters = self(code)[0].softmax(-1).max(-1)
        ids = letters.tolist()
        if END not in ids:
            return ""
        n = ids.index(END)
        if not n or 0 in ids[:n] or prob[: n + 1].min() < 0.65:
            return ""
        return "".join(self.alphabet[i - 2] for i in ids[:n])
