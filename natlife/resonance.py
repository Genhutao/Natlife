"""Learn where to turn next when a free association becomes possible.

This is an attention choice, not a speech request or a store of thoughts.
The selector does not see the text, identities, dates or vocabulary.
"""

import torch
from torch import nn

from .neural_dialogue import restore

NAME = "n1_impulse_attention"
ACTIONS = ("wander", "bridge", "episode", "motive", "response", "duration", "delivery")
INPUTS = ("connected", "memory", "adjacent", "affect", "sent", "silence", "activation", "urge", "voices")


class Resonance(nn.Module):
    def __init__(self):
        super().__init__()
        self.actions = nn.Sequential(
            nn.Linear(len(INPUTS) + len(ACTIONS), 64),
            nn.SiLU(),
            nn.Linear(64, 48),
            nn.SiLU(),
            nn.Linear(48, len(ACTIONS)),
        )

    def forward(self, sensors, seen):
        return self.actions(torch.cat((sensors, seen), 1))

    @classmethod
    def load(cls):
        ck = restore(NAME)
        if ck["schema"] != (INPUTS, ACTIONS):
            raise ValueError("resonance meaning changed")
        m = cls()
        m.load_state_dict(ck["model"])
        return m.eval()

    @torch.inference_mode()
    def pick(self, sensors, seen):
        used = torch.tensor([[float(k in seen) for k in ACTIONS]])
        logits = self(torch.tensor([sensors], dtype=torch.float32), used)[0]
        i = int(logits.argmax())
        return ACTIONS[i], float(logits.softmax(-1)[i])
