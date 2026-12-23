"""Learn who a social question addresses, and how to use the last speech act.

The policy gets a bounded categorical trace of delivered messages, never
whole utterances, a dialogue id, a user profile, or a keyword list.
"""

import torch
from torch import nn

from .affective_memory import AffectiveMemory
from .neural_dialogue import restore

NAME = "n1_social_subject"
BACKBONE = "n1_affective_temporal_spans"
ACTS = (
    "pass",
    "appetite",
    "eaten",
    "meal",
    "thirst",
    "sleep",
    "tired",
    "mood",
    "why",
    "objection",
    "permission",
    "preference",
    "current",
    "prior_self",
    "prior_peer",
    "difference",
)
TOPICS = (
    "blank",
    "appetite",
    "meal",
    "thirst",
    "sleep",
    "tired",
    "mood",
    "repair",
    "other",
    "permission",
    "preference",
    "eaten",
)
ATTENTION = ("plain", "reflect", "protect", "engage")
RESPONSES = (
    "pass",
    "appetite",
    "eaten",
    "meal",
    "thirst",
    "sleep",
    "tired",
    "steady",
    "engaged",
    "careful",
    "why",
    "objection",
    "permission",
    "preference",
    "meal_detail",
    "rest_detail",
    "mood_detail",
    "after_objection",
    "after_why",
    "preference_detail",
    "to_user",
    "earlier_me",
    "earlier_peer",
    "change",
)
OWNERS = ("unknown", "user", "other", "assistant", "dialogue")
LABELS = (ACTS, TOPICS, ATTENTION, RESPONSES, OWNERS)


class ViewNet(nn.Module):
    def __init__(self):
        super().__init__()
        src = AffectiveMemory()
        self.tok = src.tok
        self.norm = src.norm
        self.stages = src.stages
        self.att = src.att
        self.reduce = src.reduce
        self.intent = nn.Linear(240, len(ACTS))
        self.owner = nn.Linear(240, len(OWNERS))
        self.next = nn.Sequential(
            nn.Linear(sum(map(len, (ACTS, TOPICS, ATTENTION, OWNERS))), 128),
            nn.SiLU(),
            nn.Linear(128, 112),
            nn.SiLU(),
            nn.Linear(112, len(RESPONSES) + len(TOPICS) + 2),
        )

    @classmethod
    def warm(cls):
        model = cls()
        weights = restore(BACKBONE)["model"]
        model.load_state_dict({k: weights[k] for k in model.state_dict() if k in weights}, strict=False)
        return model

    @classmethod
    def load(cls, name=NAME):
        ck = restore(name)
        if ck["labels"] != LABELS:
            raise ValueError("incompatible social_subject vocabulary")
        model = cls()
        model.load_state_dict(ck["model"])
        return model.eval()

    def forward(self, ids, context):
        live = ids.gt(0).unsqueeze(-1)
        x = self.norm(self.tok(ids)) * live
        for layer in self.stages:
            x = layer(x, live)
        att = self.att(x).masked_fill(~live, -1e4).transpose(1, 2).softmax(-1)
        pooled = self.reduce((att @ x).flatten(1))
        observation = self.intent(pooled)
        speaker = self.owner(pooled)
        trajectory = self.next(torch.cat((observation.softmax(-1), speaker.softmax(-1), context), 1))
        return (observation, speaker, *trajectory.split((len(RESPONSES), len(TOPICS), 2), 1))
