"""Extended N1 focus with distinct conversational preference targets."""

import torch
from torch import nn

from .dialogue_state import CONFIG
from .neural_dialogue import restore
from .orientation import REFERENTS, TOPICS, Orientation, Topic
from .timeline import batch_text

DETAILS = ("food", "drink", "music", "colors", "books", "pets", "compliment", "warmth", "food_memory")
KINDS = TOPICS + DETAILS


class Preference(Orientation):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(3 * CONFIG.d_model, len(KINDS))

    @classmethod
    def load(cls, name="n1_preference"):
        data = restore(name)
        if data["labels"] != (KINDS, REFERENTS):
            raise ValueError("preference inventory changed")
        model = cls()
        model.load_state_dict(data["model"])
        return model.eval()

    @torch.inference_mode()
    def read(self, texts):
        a, b, _ = self(*batch_text(texts))
        p, q = a.softmax(-1).max(-1)
        u, v = b.softmax(-1).max(-1)
        return [
            Topic(KINDS[int(j)], float(i), REFERENTS[int(k)], float(l))
            for i, j, k, l in zip(p, q, v, u, strict=True)
        ]
