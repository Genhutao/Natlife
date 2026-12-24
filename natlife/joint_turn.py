"""Joint speech, reference, and motive reading from one causal turn.

The 3 legacy heads and conversational scope use one set of character
features. Each read only gets a categorical phase about the previous event.
Whether a participant or a specific action is actually recoverable is
checked independently of the linguistic prediction.
"""

import torch
from torch import nn

from .neural_dialogue import restore
from .purpose import ACTS, LIMIT, MOTIVES, PHASES, Purpose, Sense, encode

NAME = "n1_joint_turn"
PARENT = "n1_purpose_subject"
# This partitions supervision by the address of the evidence, not words.
PERSONAL = (
    "speak",
    "read",
    "hear",
    "vision",
    "learn",
    "teach",
    "typo",
    "join",
    "aware",
    "lasting",
    "tender",
    "talk_mode",
    "love_concept",
)
LOCAL = ("binary", "justify", "doubt", "refute", "stop_guess", "summary", "back")
PEER = ("interest", "peer")
MORE = tuple(x for x in (*PERSONAL, *LOCAL, *PEER) if x not in ACTS)
ACTS_ALL = ACTS + MORE
ROOMS = ("other", "purpose", "personal", "prior", "person")
SCHEMA = (ACTS_ALL, MOTIVES, MOTIVES, ROOMS)
WIDTHS = tuple(map(len, SCHEMA))
CHOICES = ("obliged", "discretion", "physical")
EXTENDED = (ACTS_ALL + CHOICES, *SCHEMA[1:])
OUTCOMES = ("prior_request", "prior_done")
RETROSPECT = (EXTENDED[0] + OUTCOMES, *EXTENDED[1:])
OUTCOMES = OUTCOMES + ("inverse_request",)
DIRECTION = (EXTENDED[0] + OUTCOMES, *EXTENDED[1:])
OUTCOMES += ("initial_request", "initial_done", "request_owner", "prior_formula")
CHRONOLOGY = (EXTENDED[0] + OUTCOMES, *EXTENDED[1:])


def room(act):
    if act == "other":
        return "other"
    if act in PERSONAL or act in CHOICES:
        return "personal"
    if act in PEER:
        return "person"
    if act in LOCAL or act in OUTCOMES:
        return "prior"
    return "purpose"


class JointTurn(Purpose):
    def __init__(self, schema=SCHEMA):
        super().__init__()
        self.schema = schema
        self.splits = tuple(map(len, schema[:-1]))
        self.labels[-1] = nn.Linear(160, sum(self.splits))
        self.route = nn.Sequential(
            nn.Linear(56 * 5 + len(PHASES), 84), nn.SiLU(), nn.Linear(84, len(ROOMS))
        )

    @classmethod
    @torch.no_grad()
    def expand(cls):
        parent = Purpose.load(PARENT)
        m = cls()
        m.load_state_dict(
            {k: t for k, t in parent.state_dict().items() if not k.startswith("labels.3.")}, strict=False
        )
        for dst, src in zip(m.labels[-1].parameters(), parent.labels[-1].parameters(), strict=True):
            dst[: len(ACTS)].copy_(src[: len(ACTS)])
            dst[len(ACTS_ALL) :].copy_(src[len(ACTS) :])
        return m

    @classmethod
    @torch.no_grad()
    def extend(cls, name, target=EXTENDED):
        parent = cls.load(name)
        size = len(parent.schema[0])
        if (
            size >= len(target[0])
            or target[0][:size] != parent.schema[0]
            or parent.schema[1:] != target[1:]
        ):
            raise ValueError("incompatible extension")
        m = cls(target)
        m.load_state_dict(
            {k: t for k, t in parent.state_dict().items() if not k.startswith("labels.3.")}, strict=False
        )
        for a, b in zip(m.labels[-1].parameters(), parent.labels[-1].parameters(), strict=True):
            a[:size].copy_(b[:size])
            a[len(target[0]) :].copy_(b[size:])
        return m

    def forward(self, x, phase):
        use = x.ne(0).unsqueeze(1)
        z = self.emb(x).transpose(1, 2)
        for layer in self.convs:
            z = (z + self.drop(torch.nn.functional.silu(layer(z)))) * use
        weights = self.attention(z).masked_fill(~use, -1e4).softmax(-1)
        joined = torch.cat(((weights @ z.transpose(1, 2)).flatten(1), z.amax(2), phase), dim=1)
        return (*self.labels(joined).split(self.splits, dim=-1), self.route(joined))

    @classmethod
    def load(cls, name=NAME):
        ck = restore(name)
        if ck["schema"] not in (
            (SCHEMA, PHASES),
            (EXTENDED, PHASES),
            (RETROSPECT, PHASES),
            (DIRECTION, PHASES),
            (CHRONOLOGY, PHASES),
        ):
            raise ValueError("orientation inventory")
        m = cls(ck["schema"][0])
        m.load_state_dict(ck["model"])
        return m.eval()

    @torch.inference_mode()
    def read(self, text, phase):
        if not text or len(text) > LIMIT:
            return Sense("other", "none", "none", 0.0, False)
        scores = self(encode([text]), torch.tensor([[float(p == phase) for p in PHASES]]))
        top = [x[0].softmax(0).max(0) for x in scores]
        a, m, n, address = [keys[int(t.indices)] for keys, t in zip(self.schema, top, strict=True)]
        p = min(float(t.values) for t in top)
        valid = (
            (m != "none") == (a in ("state", "replace", "suppose", "attribute", "check"))
            and (n != "none") == (a in ("deny", "replace"))
            and (m == "none" or m != n)
            and room(a) == address
        )
        return Sense(a, m, n, p, valid and p >= 0.91)
