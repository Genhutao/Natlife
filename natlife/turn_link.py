"""One short-turn listener, conditioned on delivered speech and current focus.
The representation holds no dialogue strings. Text spans are addressed by
learned start/end pointers, never by a food dictionary in the runtime.
"""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .role_goal_plan import VARIANTS, Speller, vector

ROOT = Path(__file__).parent
NAME = "n1_turn_link_final"
WIDTH = 39
ACTIONS = (
    "pass",
    "like",
    "avoid",
    "change",
    "erase",
    "recall",
    "ask",
    "comfort",
    "surprise",
    "aside",
    "play",
    "faster",
    "slower",
    "fast",
    "slow",
    "joy",
    "missing",
    "share",
    "celebrate",
    "loss",
    "close",
)
SPEECH = ("none", "concern", "cheer", "other", "cat")
PACE = ("none", "quick", "gentle")
TASTE = ("none", "liked", "avoided")
RESULT = ("none", "won", "near", "miss")
SCHEMA = (SPEECH, PACE, TASTE, RESULT)
VOICE = (ACTIONS[1:], ("plain", "cat"), VARIANTS)
SLOT = "◇"


def batch(texts):
    if any(not 0 < len(x) <= WIDTH for x in texts):
        raise ValueError("length")
    return torch.tensor([[1 + ord(c) % 4093 for c in s] + [0] * (WIDTH - len(s)) for s in texts])


class Link(nn.Module):
    def __init__(self):
        super().__init__()
        self.alphabet = nn.Embedding(4094, 40, padding_idx=0)
        self.stack = nn.Sequential(
            nn.Conv1d(42, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv1d(64, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv1d(64, 64, 3, padding=1),
            nn.GELU(),
        )
        self.point = nn.Conv1d(64, 2, 1)
        self.reply = nn.Sequential(
            nn.Linear(128 + sum(map(len, SCHEMA)), 112),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(112, len(ACTIONS)),
        )

    def forward(self, x, context):
        positions = torch.arange(WIDTH, device=x.device).float().unsqueeze(0)
        ends = x.ne(0).float().sum(1, keepdim=True).sub(1)
        boundary = torch.stack([(positions + ends * 0).eq(0), positions.eq(ends)], 1).float()
        h = self.stack(torch.cat([self.alphabet(x).transpose(1, 2), boundary * 3], 1))
        mask = x.ne(0).unsqueeze(1)
        z = torch.cat(
            [
                h.masked_fill(~mask, -1e4).amax(2),
                (h * mask.float()).sum(2) / mask.float().sum(2).clamp_min(1),
                context * 4,
            ],
            1,
        )
        return self.reply(z), self.point(h).masked_fill(~mask, -1e4)


class Listener:
    def __init__(self, reader, voice):
        self.reader = reader.eval()
        self.voice = voice.eval()

    @classmethod
    def load(cls, name=NAME):
        raw = torch.load(ROOT / "adapters" / (name + ".pt"), map_location="cpu", weights_only=True)
        if raw["labels"] != (SCHEMA, VOICE) or raw["width"] != WIDTH:
            raise ValueError("mismatched listener")
        m = Link()
        m.load_state_dict(raw["reader"], strict=True)
        voice = Speller(VOICE, *raw["vocab"])
        voice.load_state_dict(raw["voice"], strict=True)
        return cls(m, voice)

    @torch.inference_mode()
    def read(self, text, state):
        if not 0 < len(text) <= WIDTH:
            return None
        logits, spans = self.reader(batch([text]), vector([state], SCHEMA))
        conf, index = F.softmax(logits[0], 0).max(0)
        act = ACTIONS[int(index)]
        if act == "pass" or float(conf) < 0.987:
            return None
        part = ""
        if act in ("like", "avoid", "change"):
            certainty, idx = spans[0].softmax(-1).max(1)
            left, right = idx.tolist()
            if float(certainty.min()) < 0.78 or left > right or not 0 <= left <= right < len(text):
                return None
            part = text[left : right + 1]
        return act, part, round(float(conf), 6)
