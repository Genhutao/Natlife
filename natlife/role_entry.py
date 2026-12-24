"""A short-turn N1 stage direction reader. No text templates are used at inference."""

from dataclasses import dataclass, replace

import torch
from torch import nn

from .ensemble_cast import Casting
from .neural_dialogue import restore
from .role_goal_model import Block
from .role_goal_plan import VARIANTS, Speller
from .theatre_model import Interpretation
from .verbatim import encode

LABELS = ("pass", "block", "stay", "exit", "describe", "cat", "knight", "villain")
MAX_TURN = 36


@dataclass(frozen=True)
class Entry:
    kind: str = "pass"
    confidence: float = 0.0


class RoleEntry(nn.Module):
    """Same local blocks and positional features as the scene reader, compact vocabulary."""

    def __init__(self, vocabulary, dictionary):
        super().__init__()
        self.vocabulary = tuple(vocabulary)
        lookup = torch.ones(22024, dtype=torch.long)
        lookup[0] = 0
        lookup[list(vocabulary)] = torch.arange(2, len(vocabulary) + 2)
        self.register_buffer("index", lookup, persistent=False)
        self.embedding = nn.Embedding(len(vocabulary) + 2, 64, padding_idx=0)
        self.norm = nn.LayerNorm(64)
        self.offset = nn.Linear(4, 64)
        self.local = nn.ModuleList(Block(d) for d in (1, 1, 2, 4))
        self.attend = nn.Linear(64, 4)
        self.classify = nn.Sequential(
            nn.Linear(256, 128), nn.SiLU(), nn.LayerNorm(128), nn.Dropout(0.07),
            nn.Linear(128, len(LABELS)),
        )
        self.voice = Speller((VARIANTS,), *dictionary)

    def forward(self, ids):
        mask = ids.ne(0).unsqueeze(-1)
        valid = mask.float()
        pos = valid.cumsum(1)
        n = valid.sum(1, keepdim=True).clamp_min(1)
        coords = torch.cat((pos / n, 1 - pos / n, pos.eq(1).float(), pos.eq(n).float()), -1)
        x = (self.norm(self.embedding(self.index[ids])) + self.offset(coords)) * valid
        for layer in self.local:
            x = layer(x, valid)
        focus = self.attend(x).masked_fill(~mask, -1e4).transpose(1, 2).softmax(-1)
        return self.classify((focus @ x).flatten(1))

    @classmethod
    def load(cls, name="n1_role_entry"):
        ck = restore(name)
        if ck["schema"] != (LABELS, VARIANTS):
            raise ValueError("incompatible role entry checkpoint")
        model = cls(ck["vocabulary"], ck["dictionary"])
        model.load_state_dict(ck["model"])
        return model.eval()

    @torch.inference_mode()
    def perceive(self, text):
        text = text.strip()
        if not 1 <= len(text) <= MAX_TURN:
            return Entry()
        p, i = self(encode([text])).softmax(-1).max(1)
        score = float(p)
        return Entry(LABELS[int(i)] if score >= 0.92 else "pass", score)

    @torch.inference_mode()
    def describe(self, variant=0):
        return self.voice.spell((VARIANTS[variant % len(VARIANTS)],))

    @staticmethod
    def revise(entry, view, theatre, role, prior, third, day, turn, *, ablate=""):
        """Recompute the proposal from the untouched prior. Never keep a speculative alias."""
        kind = entry.kind
        if kind == "pass":
            return view
        if kind in ("stay", "exit"):
            cue = kind if role != "none" else "plain"
        elif kind in ("block", "describe"):
            cue = "plain"
        else:
            cue = "enter_" + kind
        reading = Interpretation(cue, torch.zeros_like(view.reading.entity), entry.confidence)
        proposal = theatre.memory.binding.propose(reading, role, prior, day, turn, ablate=ablate)
        if cue == "plain":
            # Inhibit name/cast changes. Ordinary speech, recall and exact copy stay available.
            proposal = replace(proposal, signal=None, route="inherit", source=None)
        return Casting(reading, proposal, third, None, entry.confidence, False)
