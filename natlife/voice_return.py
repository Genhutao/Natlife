"""N1 floor and invitation correction conditioned on a conversation's live turn state.

The classifier adjusts evidence before the existing recurrent policy. It has no
response vocabulary and does not run during idle ticks.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .initiative_model import EXTRA
from .neural_dialogue import restore
from .role_goal_model import Block
from .turntaking import DETAIL_ACTIONS, DETAIL_CUES, D
from .verbatim import encode

NAME = "n1_voice_return"
FLOOR = "n1_voice_coupled"
RESUME = "n1_resumption_boundaries"
TIMING = "n1_timing"
CUES = ("inherit", *DETAIL_CUES[:-1])
INVITATIONS = ("inherit", *EXTRA)
FLAGS = ("available", "suspended", "delayed", "performing")
SCHEMA = (CUES, INVITATIONS, DETAIL_ACTIONS, DETAIL_CUES, FLAGS, D)
WIDTH = len(DETAIL_CUES) + len(DETAIL_ACTIONS) + len(FLAGS) + D


@dataclass(frozen=True)
class Context:
    cue: str = "ordinary"
    action: str = "pass"
    state: torch.Tensor | None = None
    available: bool = True
    suspended: bool = False
    delayed: bool = False
    performing: bool = False

    @classmethod
    def read(cls, c):
        return cls(
            c.floor_cue,
            c.floor_action,
            c.floor_state,
            bool(c.open),
            c.suspended is not None,
            c.delayed is not None,
            c.active_role != "none" or getattr(c, "description_state", None) is not None,
        )

    def vector(self):
        cue = [self.cue == s for s in DETAIL_CUES]
        action = [self.action == s for s in DETAIL_ACTIONS]
        flags = [getattr(self, f) for f in FLAGS]
        discrete = torch.tensor(cue + action + flags, dtype=torch.float32)
        hidden = torch.zeros(D) if self.state is None else self.state.detach().cpu().reshape(D)
        return torch.cat((discrete, hidden))


class VoiceReturn(nn.Module):
    """Two selective observation heads. Only the parent controller produces actions."""

    def __init__(self, vocab):
        super().__init__()
        lookup = torch.ones(22024, dtype=torch.long)
        lookup[0] = 0
        lookup[list(vocab)] = torch.arange(2, len(vocab) + 2)
        self.register_buffer("index", lookup, persistent=False)
        self.words = nn.Embedding(len(vocab) + 2, 64, padding_idx=0)
        self.norm = nn.LayerNorm(64)
        self.pos = nn.Linear(4, 64)
        self.blocks = nn.ModuleList(Block(i) for i in (1, 1, 2, 4, 8))
        self.focus = nn.Linear(64, 4)
        self.history = nn.Sequential(nn.Linear(WIDTH, 48), nn.SiLU(), nn.LayerNorm(48))
        self.read = nn.Sequential(
            nn.Linear(256 + 48, 144), nn.SiLU(), nn.LayerNorm(144), nn.Dropout(0.08)
        )
        self.floor = nn.Linear(144, len(CUES))
        self.invite = nn.Linear(144, len(INVITATIONS))

    def forward(self, ids, history):
        mask = ids.ne(0).unsqueeze(-1)
        valid = mask.float()
        pos = valid.cumsum(1)
        n = valid.sum(1, keepdim=True).clamp_min(1)
        coords = torch.cat((pos / n, 1 - pos / n, pos.eq(1).float(), pos.eq(n).float()), -1)
        x = (self.norm(self.words(self.index[ids])) + self.pos(coords)) * valid
        for block in self.blocks:
            x = block(x, valid)
        weights = self.focus(x).masked_fill(~mask, -1e4).transpose(1, 2).softmax(-1)
        pooled = (weights @ x).flatten(1)
        z = self.read(torch.cat((pooled, self.history(history)), -1))
        return self.floor(z), self.invite(z)

    @classmethod
    def load(cls, name=NAME):
        data = restore(name)
        if data["schema"] != SCHEMA:
            raise ValueError("incompatible N1 voice return weights")
        model = cls(data["vocab"])
        model.load_state_dict(data["model"])
        return model.eval()

    @staticmethod
    def evidence(logits):
        # Outside the supported semantics, return control to the original reader.
        prob = logits.softmax(-1)
        if float(prob[0, 1:].max()) < 0.86:
            return None
        return prob[:, 1:] / (1.0 - prob[:, :1]).clamp_min(1e-8)

    @torch.inference_mode()
    def hear(self, floor, text, previous):
        """Pure read of the prior. A projection and a commit can share one result."""
        if text is None:
            return floor.sense(None, previous.state), None
        if floor.cues != DETAIL_CUES or floor.actions != DETAIL_ACTIONS:
            raise ValueError("voice return requires the detailed N1 floor")
        raw, intent = self(encode([text]), previous.vector()[None])
        pulse, invitation = self.evidence(raw), self.evidence(intent)
        if pulse is None:
            decision = floor.sense(text, previous.state)
        else:
            x = F.pad(pulse.to(floor.choose.weight), (0, 1))
            output, state = floor(x[:, None], previous.state)
            decision = floor.cues[int(x.argmax())], floor.actions[int(output.argmax())], state
        return decision, None if invitation is None else invitation.clamp_min(1e-9).log()

    def consider(self, conversation, text):
        return self.hear(conversation._floor_model(), text, Context.read(conversation))
