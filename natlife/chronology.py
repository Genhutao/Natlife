"""Learn the difference between a personal report, retrospective question and fact inquiry."""

from torch import nn

from .neural_dialogue import restore
from .recall_sensor import EVENTS, ReportSensor
from .timeline import batch_text

ACTIONS = (*EVENTS, "lookup", "statement", "address")


class Chronology(ReportSensor):
    def __init__(self):
        super().__init__()
        self.label[1] = nn.Linear(self.label[1].in_features, len(ACTIONS))

    @classmethod
    def load(cls,name="n1_chronology"):
        d = restore(name)
        if d["queries"] != ACTIONS:
            raise ValueError("wrong chronology version")
        net = cls()
        net.load_state_dict(d["model"])
        return net.eval()

    def predict(self, text):
        scores = self(*batch_text([text]))[1].softmax(-1)
        p, idx = scores.max(-1)
        return ACTIONS[int(idx)], float(p)
