"""Learn to distinguish a memory question from a new statement or a change of name."""

import torch
from torch import nn

from .stance import Empathy
from .timeline import batch_text

QUERIES = ("plain", "recent", "earliest", "yesterday", "previous", "agent", "last_role", "today")


class EchoSensor(Empathy):
    def __init__(self):
        super().__init__()
        self.label[1] = nn.Linear(self.label[1].in_features, len(QUERIES))

    @classmethod
    def load(cls):
        from .neural_dialogue import restore

        data = restore("n1_echo")
        if data["queries"] != QUERIES:
            raise ValueError("wrong readout")
        net = cls()
        net.load_state_dict(data["model"])
        return net.eval()

    @torch.inference_mode()
    def predict(self, text):
        logits = self(*batch_text([text]))[1]
        p, choice = logits.softmax(-1).max(-1)
        return QUERIES[int(choice)], float(p)
