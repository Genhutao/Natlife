"""A compact relational concept between turns, with no text or per-query prompt.

The surface reader identifies grammatical roles. The second part of the
network learns to bind a reflexive object to a holder and a fragment to the
latest accepted relation. Empty focus is a distinct trained input.
"""

from dataclasses import dataclass

import torch
from torch import nn

from .expression import LIMIT, encode
from .joint_turn import JointTurn
from .neural_dialogue import restore

NAME = "n1_relationship"
PARENT = "n1_joint_direction"
FORMS = (
    "pass",
    "ask",
    "state",
    "how",
    "define",
    "trait",
    "opinion",
    "why",
    "repair",
    "switch",
    "which",
    "rephrase",
    "brief",
    "unclear",
)
PEOPLE = ("none", "agent", "user", "other", "generic")
OBJECTS = (*PEOPLE, "both", "ambiguous")
TONES = ("none", "warm", "cold")
SURFACE = (FORMS, (*PEOPLE, "inherit"), (*OBJECTS, "reflexive", "inherit"), (*TONES, "inherit"))
FOCUS = (PEOPLE, OBJECTS, TONES)
ANGLES = (
    "pass",
    "self_regard",
    "self_judge",
    "self_why",
    "self_short",
    "self_what",
    "self_rephrase",
    "self_how",
    "self_describe",
    "care_you",
    "care_why",
    "care_short",
    "care_other",
    "user_regard",
    "user_kind",
    "user_hurt",
    "user_how",
    "kind_concept",
    "peer_regard",
    "both_regard",
    "relation_clarify",
)
RESULT = (ANGLES, *FOCUS, ("direct", "linked"))
SCHEMA = (SURFACE, FOCUS, RESULT)
EMPTY = ("none", "none", "none")
SKIP = ("pass", *EMPTY)
IGNORE = (*SKIP, "direct")


def parts(items, fields):
    return torch.tensor(
        [[axis.index(value) for axis, value in zip(fields, row, strict=True)] for row in items]
    )


def indicators(ids, fields):
    return torch.cat(
        [torch.nn.functional.one_hot(ids[:, i], len(labels)).float() for i, labels in enumerate(fields)],
        1,
    )


@dataclass(frozen=True)
class Relation:
    form: str
    owner: str
    target: str
    tone: str
    angle: str
    link: bool
    confidence: float


SCOPE_FORMS = FORMS + ("report", "conditional", "attribute", "refer", "peer_repair", "item")
SCOPE_OBJECTS = OBJECTS + ("food", "cooking", "work", "pastime", "speech", "speech_self")
SCOPE_SURFACE = (SCOPE_FORMS, SURFACE[1], (*SCOPE_OBJECTS, "reflexive", "inherit"), SURFACE[3])
SCOPE_FOCUS = (PEOPLE, SCOPE_OBJECTS, TONES, ("none", "said", "question", "report"))
SCOPE_ANGLES = ANGLES + (
    "third_hurt",
    "third_kind",
    "third_repair",
    "self_possible",
    "user_known_kind",
    "user_known_hurt",
    "quoted_care",
    "quoted_self",
    "taste_dish",
    "cook",
    "taste_work",
    "activity_like",
    "about_self",
    "about_user",
    "about_you",
    "about_other",
)
SCOPE_RESULT = (SCOPE_ANGLES, PEOPLE, SCOPE_OBJECTS, TONES, RESULT[-1])
SCOPED = (SCOPE_SURFACE, SCOPE_FOCUS, SCOPE_RESULT)

# New formats are appended. Older checkpoints remain loadable.
TRACE_FORMS = (*SCOPE_FORMS, "redirect", "withdraw", "emotion", "recall_state", "other_hypothesis")
TRACE_SURFACE = (TRACE_FORMS, *SCOPE_SURFACE[1:])
TRACE_ANGLES = (
    *SCOPE_ANGLES,
    "withdrawn",
    "remember_kind",
    "remember_hurt",
    "remember_unknown",
    "care_worry",
    "self_sad",
    "self_joy",
    "self_feel",
    "third_possible",
)
TRACE_RESULT = (TRACE_ANGLES, *SCOPE_RESULT[1:])
TRACE = (TRACE_SURFACE, SCOPE_FOCUS, TRACE_RESULT)


class RelationNet(nn.Module):
    def __init__(self, schema=SCHEMA):
        super().__init__()
        self.schema = schema
        self.surface, self.focus, self.result = schema
        parent = JointTurn()
        self.emb = parent.emb
        self.convs = parent.convs
        self.dropout = parent.drop
        self.attention = nn.Conv1d(56, 6, 1)
        self.classify = nn.Sequential(
            nn.Linear(56 * 7, 192),
            nn.SiLU(),
            nn.Dropout(0.08),
            nn.Linear(192, sum(map(len, self.surface))),
        )
        self.bind = nn.Sequential(
            nn.Linear(sum(map(len, (*self.surface, *self.focus))), 156),
            nn.SiLU(),
            nn.Linear(156, 136),
            nn.SiLU(),
            nn.Linear(136, sum(map(len, self.result))),
        )

    @classmethod
    @torch.no_grad()
    def warm(cls, schema=SCHEMA):
        parent = JointTurn.load(PARENT)
        net = cls(schema)
        net.emb.load_state_dict(parent.emb.state_dict())
        net.convs.load_state_dict(parent.convs.state_dict())
        net.attention.weight[:4].copy_(parent.attention.weight)
        net.attention.bias[:4].copy_(parent.attention.bias)
        return net

    @classmethod
    def load(cls, name=NAME):
        ck = restore(name)
        if ck["schema"] not in (SCHEMA, SCOPED, TRACE):
            raise ValueError("incompatible role labels")
        net = cls(ck["schema"])
        net.load_state_dict(ck["model"], strict=True)
        return net.eval()

    def read(self, ids):
        valid = ids.ne(0).unsqueeze(1)
        z = self.emb(ids).transpose(1, 2)
        for conv in self.convs:
            z = (z + self.dropout(torch.nn.functional.silu(conv(z)))) * valid
        attention = self.attention(z).masked_fill(~valid, -1e4).softmax(-1)
        values = (attention @ z.transpose(1, 2)).flatten(1)
        features = torch.cat([values, z.amax(2)], 1)
        return self.classify(features).split(tuple(map(len, self.surface)), 1)

    def resolve(self, slots, focus):
        z = self.bind(torch.cat([slots, focus], 1))
        return z.split(tuple(map(len, self.result)), 1)

    def forward(self, x, focus):
        first = self.read(x)
        second = self.resolve(torch.cat([v.softmax(1) for v in first], 1), focus)
        return (*first, *second)

    @torch.inference_mode()
    def understand(self, text, history=EMPTY):
        if not text or len(text) > LIMIT:
            return
        empty = all(v == "none" for v in history)
        if len(self.focus) == 4 and len(history) == 3:
            history = (*history, "none" if empty else "question")
        prior = indicators(parts([history], self.focus), self.focus)
        scores = self(encode([text]), prior)
        labels = []
        confidence = 1.0
        for group, logits in zip((*self.surface, *self.result), scores, strict=True):
            value, cell = logits[0].softmax(0).max(0)
            labels.append(group[int(cell)])
            confidence = min(confidence, float(value))
        form, _, _, _, angle, owner, target, tone, source = labels
        if angle == "pass" or form == "pass" or (source == "linked" and empty):
            return
        return Relation(form, owner, target, tone, angle, source == "linked", confidence)
