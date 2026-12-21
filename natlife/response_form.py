"""Learn a compositional transition from current meaning, requested form and expiring focus."""

import torch
from torch import nn
from torch.nn import functional as F

from .attention_plan import AFFINITIES, QUESTS, STYLES, UPDATE, FocusPolicy, Plan
from .dialogue_state import SIGNALS
from .framing import FORMS, PERFORM, SUBJECTS
from .neural_dialogue import restore

HISTORY = QUESTS + PERFORM + ("role_fun", "role_understand", "role_company")
DELIVERIES = (
    STYLES
    + PERFORM
    + (
        "role_fun",
        "role_understand",
        "role_company",
        "why_fun",
        "example_fun",
        "explain_love",
        "explain_performance",
        "explain_affection",
        "because_affection",
        "explain_food",
        "explain_understand",
    )
)
LABELS = (DELIVERIES, UPDATE, SIGNALS)


class ResponseForm(FocusPolicy):
    subjects = SUBJECTS
    history = HISTORY
    labels = LABELS

    def __init__(self):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Linear(len(self.subjects) + len(FORMS) + len(self.history) + len(AFFINITIES) + 3, 184),
            nn.SiLU(),
            nn.Linear(184, 176),
            nn.SiLU(),
        )
        self.output = nn.ModuleList(nn.Linear(176, len(v)) for v in self.labels)

    def forward(self, meaning, requested, past, interests, gap, role, current):
        h = self.layer(
            torch.cat(
                (meaning, requested, past, interests, gap[:, None], role[:, None], current[:, None]), 1
            )
        )
        return tuple(head(h) for head in self.output)

    @classmethod
    def load(cls, name="n1_purpose_form"):
        d = restore(name)
        if d["labels"] != (cls.subjects, FORMS, cls.history, cls.labels):
            raise ValueError("incompatible dialogue semantics")
        net = cls()
        net.load_state_dict(d["model"])
        return net.eval()

    def plan(self, topic, previous, affinity, turn, day, role, current, *, form="plain"):
        def one(value, labels):
            return F.one_hot(torch.tensor([labels.index(value)]), len(labels)).float()

        last = previous.question if previous else "pass"
        gap = 8 if previous is None or day != previous.day else min(8, turn - previous.source)
        stamps = [torch.tensor([v], dtype=torch.float32) for v in (gap / 8, role != "none", current)]
        outputs = self(
            one(topic, self.subjects), one(form, FORMS), one(last, self.history), affinity[None], *stamps
        )
        items = [x.softmax(-1).max(1) for x in outputs]
        return Plan(
            *(v[int(i)] for v, (_, i) in zip(self.labels, items, strict=True)),
            min(float(p) for p, _ in items),
        )
