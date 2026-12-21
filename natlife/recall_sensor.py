"""Read intent and the time of a reported sensation separately from emotional polarity."""

from torch import nn

from .echo_sensor import QUERIES, EchoSensor
from .neural_dialogue import restore
from .timeline import batch_text

EVENTS = (*QUERIES, "past_report", "retract", "hypothetical")


class ReportSensor(EchoSensor):
    def __init__(self):
        super().__init__()
        self.label[1] = nn.Linear(self.label[1].in_features, len(EVENTS))

    @classmethod
    def load(cls):
        data = restore("n1_reports")
        if data["queries"] != EVENTS:
            raise ValueError("incompatible event inventory")
        net = cls()
        net.load_state_dict(data["model"])
        return net.eval()

    def predict(self, text):
        logits = self(*batch_text([text]))[1]
        prob, choice = logits.softmax(-1).max(-1)
        return EVENTS[int(choice)], float(prob)
