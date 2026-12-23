"""Who is being invited to speak? Distinguish a handoff from a question about one."""

import torch
from torch import nn

from .neural_dialogue import restore
from .reverie import CHARS, LIMIT, encode

NAME = "n1_floor_invite"
ACTS = ("pass", "invite", "new_topic", "reason", "reported", "quiet", "reflect", "ask_other")


class Invitation(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(CHARS + 1, 40, padding_idx=0)
        self.parts = nn.ModuleList(nn.Conv1d(40, 48, k) for k in (2, 3, 4, 6))
        self.read = nn.Sequential(
            nn.Linear(48 * 4 + 40, 96), nn.SiLU(), nn.Dropout(0.15), nn.Linear(96, len(ACTS))
        )

    def forward(self, tokens):
        z = self.embedding(tokens).transpose(1, 2)
        v = [layer(z).amax(-1) for layer in self.parts]
        v.append(z.sum(2) / tokens.ne(0).float().sum(-1, keepdim=True).clamp_min(1))
        return self.read(torch.cat(v, -1))

    @classmethod
    def load(cls, name=NAME):
        ck = restore(name)
        if ck["acts"] != ACTS:
            raise ValueError("speech acts")
        net = cls()
        net.load_state_dict(ck["model"])
        return net.eval()

    @torch.inference_mode()
    def readout(self, text):
        if len(text) > LIMIT:
            return "pass", 0.0
        score, i = self(encode([text])).softmax(-1)[0].max(0)
        return ACTS[int(i)], float(score)
