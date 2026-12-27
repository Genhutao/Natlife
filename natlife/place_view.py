"""One-event learned lens for questions about nested speech.

Inputs are the new utterance only. The model cannot see the answer, the
number of active objects or earlier sentences. It distinguishes the asked
role and two optional anchors. The statement tagger reads separate assertions.
"""

from dataclasses import dataclass

import torch

from .claims import ClaimReader
from .neural_dialogue import restore
from .quantity_net import code

ACTIONS = (
    "skip",
    "assert",
    "holder",
    "belief",
    "truth",
    "contrast",
    "relayers",
    "outer",
    "nearest",
    "agent",
    "rumour",
    "possible",
    "rejected",
)
LABELS = (ACTIONS, ("unbound", "object", "person", "both"), ("other", "write", "read"))
SCHEMA = (*LABELS, ("object", "person", "reserved"))
BOUND_SCHEMA = (*LABELS, ("object", "person", "location"))
SOURCE_ACTS = ("outer", "nearest", "relayers", "agent")


@dataclass(frozen=True)
class View:
    act: str
    entity: str = ""
    person: str = ""
    confidence: float = 1.0
    location: str = ""


class Lens(ClaimReader):
    def __init__(self):
        super().__init__(labels=LABELS)
        self.location_reader = False

    @classmethod
    def load(cls, name="n1_place_view"):
        ck = restore(name)
        if ck["schema"] not in (SCHEMA, BOUND_SCHEMA):
            raise ValueError("invalid place-view schema")
        reader = cls()
        reader.location_reader = ck["schema"] == BOUND_SCHEMA
        reader.load_state_dict(ck["model"])
        return reader.eval()

    @torch.inference_mode()
    def read(self, texts):
        if not texts:
            return []
        if any(not s or len(s) > 94 for s in texts):
            raise ValueError("expect short events")
        result = self(*code(texts))
        scores, labels = zip(*(o.softmax(-1).max(-1) for o in result), strict=True)
        seen = []
        for i, text in enumerate(texts):
            intent = ACTIONS[int(labels[0][i])]
            conf = min(float(p[i]) for p in scores[:3])
            spans = labels[-1][i].tolist()
            values = []
            used = set()
            for a, b in zip(spans[::2], spans[1::2], strict=True):
                if a == b == 0:
                    values.append("")
                elif 1 <= a <= b <= len(text) and b - a < 24 and not used.intersection(range(a, b + 1)):
                    values.append(text[a - 1 : b])
                    used.update(range(a, b + 1))
                else:
                    break
            write = intent == "assert"
            phase = 0 if intent == "skip" else 1 if write else 2
            if (
                intent == "skip"
                or len(values) != 3
                or (values[-1] and (not self.location_reader or intent not in SOURCE_ACTS))
                or conf < 0.82
                or (bool(values[0]) + 2 * bool(values[1])) != int(labels[1][i])
                or int(labels[2][i]) != phase
                or float(scores[-1][i].min()) < 0.55
            ):
                seen.append(None)
                continue
            seen.append(View(intent, *values[:2], min(conf, float(scores[-1][i].min())), values[2]))
        return seen
