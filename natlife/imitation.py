"""Bind a request for a written imitation to a sound and an action.

Learn the two factors with the same two five-way heads as the local time
reader. No utterance table, keyword matching or conversation transcript.
"""

from dataclasses import dataclass

import torch

from .moment import LIMIT, Moment, inputs
from .neural_dialogue import restore

NAME = "n1_imitation_scope"
ACTS = ("pass", "once", "twice", "thrice", "stop")
SOUNDS = ("none", "meow", "bark", "quack", "previous")
SCHEMA = (ACTS, SOUNDS)


@dataclass(frozen=True)
class Cue:
    action: str
    sound: str
    confidence: float


class Imitation(Moment):
    @classmethod
    def load(cls, name=NAME):
        data = restore(name)
        if data["schema"] != SCHEMA:
            raise ValueError("changed imitation labels")
        model = cls()
        model.load_state_dict(data["model"])
        return model.eval()

    @torch.inference_mode()
    def read(self, text):
        text = text.strip()
        if not 0 < len(text) <= LIMIT:
            return
        a, s = [x[0].softmax(-1).max(0) for x in self(*inputs([text]))]
        p = min(float(a.values), float(s.values))
        if not a.indices or not s.indices or p < 0.965:
            return
        return Cue(ACTS[int(a.indices)], SOUNDS[int(s.indices)], p)
