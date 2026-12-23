"""Ground a follow-up in an action the model actually performed, not a lexical guess.

The heads jointly infer the direction of a question, its event cue, and the
kind of explanation offered. A separate input records if an explanation was
solicited. Nothing here reads chat history or confirms the model's own guess.
"""

import torch
from torch import nn

from .invitation import Invitation
from .neural_dialogue import restore
from .reverie import LIMIT, encode

NAME = "n1_action_cue"
INTENTS = (
    "other",
    "curious",
    "known",
    "self",
    "guess",
    "release",
    "retract",
    "tell",
    "meow",
    "bark",
    "play",
    "laugh",
    "again",
    "deny_guess",
)
TARGETS = ("recent", "copy", "math", "note", "initiative")
WHY = ("none", "precision", "attention", "playful", "response", "unspecified")
STATES = ("clear", "observed", "asking", "offered", "told")


class ActionCue(Invitation):
    def __init__(self):
        super().__init__()
        self.read = nn.Sequential(
            nn.Linear(48 * 4 + 40 + len(STATES), 144),
            nn.SiLU(),
            nn.Dropout(0.14),
            nn.Linear(144, len(INTENTS) + len(TARGETS) + len(WHY)),
        )

    def forward(self, tokens, state):
        z = self.embedding(tokens).transpose(1, 2)
        v = [layer(z).amax(-1) for layer in self.parts]
        v.append(z.sum(2) / tokens.ne(0).float().sum(-1, keepdim=True).clamp_min(1))
        return self.read(torch.cat((*v, state), -1))

    @classmethod
    def load(cls, name=NAME):
        data = restore(name)
        if data["schema"] != (INTENTS, TARGETS, WHY, STATES):
            raise ValueError("changed action cue ontology")
        m = cls()
        m.load_state_dict(data["model"])
        return m.eval()

    @torch.inference_mode()
    def infer(self, text, state):
        if len(text) > LIMIT or not text:
            return "other", "recent", "none", 0.0, 0.0, 0.0
        s = torch.tensor([[float(x == state) for x in STATES]])
        parts = self(encode([text]), s)[0].split([len(INTENTS), len(TARGETS), len(WHY)])
        scores = [v.softmax(-1).max(0) for v in parts]
        return (
            *(labels[int(i)] for labels, (_, i) in zip((INTENTS, TARGETS, WHY), scores)),
            *(float(p) for p, _ in scores),
        )
