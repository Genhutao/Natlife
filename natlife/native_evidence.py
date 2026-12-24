"""Learn an utterance's evidential status separately from its topic and value.

The same Adhara2 residual stream and tied vocabulary realize both an
associated value and a statement of uncertainty. Only the two original
plastic matrices carry per-experience state.
"""

import json
from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .native_plastic import Plastic
from .native_plastic import load as plastic_load
from .native_trace import DIM, FIELDS, STEPS, batch
from .native_trace_fit import REPORT, STORE, digest
from .native_trace_runtime import GAIN

# Current evidence, not a list of past questions.
ACTIONS = ("other", "record", "recall", "missing", "partial")
PARENT = "v7"
NAME = "native_evidence"


class Status(nn.Module):
    """A separate view of statement vs question vs non-assertion.

    The penultimate classifier sees the semantic representation and the
    result of competition, never a raw reply, a user history or a task id.
    """

    def __init__(self, net):
        super().__init__()
        self.register_buffer("features", net.features.detach(), persistent=False)
        self.null = nn.Parameter(net.null.detach().clone())
        self.input = deepcopy(net.input)
        self.mixers = deepcopy(net.mixers)
        self.norm = deepcopy(net.norm)
        self.pool = deepcopy(net.pool)
        self.reduce = deepcopy(net.reduce)
        self.role = deepcopy(net.role)
        self.topic = deepcopy(net.field)
        self.central = nn.Sequential(nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 24))
        self.choose = nn.Sequential(nn.Linear(24 + 3 + 8, 96), nn.SiLU(), nn.Linear(96, len(ACTIONS)))
        self.requires_grad_(True)

    def forward(self, item):
        valid = item.context.ne(0)
        valid[:, 0] = True
        mask = valid.unsqueeze(-1)
        char = (
            self.features[item.parts].sum(2) / item.parts.ne(0).sum(-1, keepdim=True).clamp_min(1).sqrt()
        )
        x = self.input(torch.cat((char, self.features[item.context]), -1))
        x[:, 0] = self.null
        x = F.dropout(x, 0.10, self.training) * mask
        for block in self.mixers:
            x = block(x, mask)
        x = self.norm(x)
        pooled = self.pool(x).masked_fill(~mask, -1e4).transpose(1, 2).softmax(-1) @ x
        z = self.reduce(pooled.flatten(1))
        role = self.role(z)
        field = self.topic(z)[:, : len(FIELDS)]
        return torch.cat((self.central(z).tanh(), role.softmax(-1) * 3), 1), role, field

    def assess(self, summary, score, strength):
        # Provide centered nonlinear features for a high-confidence match,
        # a weak neighbour, or no measureable support.
        x = torch.stack(
            (
                score,
                score.square(),
                score.clamp_min(0.0),
                strength,
                strength.square(),
                strength * score,
                torch.exp(5 * (score - 1)),
                torch.exp(-10 * strength),
            ),
            -1,
        )
        return self.choose(torch.cat([summary, x * 4], dim=-1))


class Expression(nn.Module):
    """Learn directions in the native token subspace, including EOS."""

    def __init__(self):
        super().__init__()
        self.word = nn.Sequential(
            nn.Linear(len(FIELDS) + 2, 96),
            nn.SiLU(),
            nn.Linear(96, 128),
            nn.SiLU(),
            nn.LayerNorm(128),
            nn.Linear(128, STEPS * DIM),
        )

    def forward(self, topic, decision):
        x = torch.cat([topic, decision], dim=-1)
        return F.normalize(self.word(x).view(-1, STEPS, DIM), dim=-1)


@dataclass
class Response:
    states: torch.Tensor
    signal: float
    read: float
    field: str
    strength: float
    consolidation: float
    evidence: bool
    action: str
    confidence: float

    @property
    def active(self):
        # The parent runtime uses "active" to indicate an inserted residual.
        # The answer report distinguishes it from actual episodic evidence.
        return self.evidence or self.action in ("missing", "partial")


class Evidence(Plastic):
    def __init__(self, fw, net, status, expression):
        super().__init__(fw, net)
        self.status = status
        self.expression = expression

    @torch.no_grad()
    def inspect(self, text, similarity=-1.0, strength=0.0):
        item = batch(self.fw.tokenizer, [text])
        summary, linguistic, field = self.status(item)
        scores = self.status.assess(summary, torch.tensor([similarity]), torch.tensor([strength]))
        conf, choice = scores[0].softmax(-1).max(0)
        return ACTIONS[int(choice)], float(conf), linguistic[0].softmax(-1), field[0].softmax(-1)

    @torch.no_grad()
    def write(self, event):
        action, confidence, roles, _ = self.inspect(event)
        if action == "record":
            row = super().write(event)
        else:
            row = dict(
                role="none", confidence=round(float(roles[2]), 5), fields=[], update=0.0, writes=[]
            )
        return dict(**row, status=action, status_confidence=round(confidence, 5))

    @torch.no_grad()
    def read(self, question):
        match = super().read(question)
        action, confidence, roles, topic = self.inspect(question, match.signal, match.strength)
        grounding = action == "recall" and match.active
        state = match.states
        if action in ("missing", "partial"):
            key = F.one_hot(topic.argmax(), len(FIELDS)).float()[None]
            choice = F.one_hot(torch.tensor([ACTIONS.index(action) - 3]), 2).float()
            state = self.expression(key, choice)[0] @ self.net.lift.T
        return Response(
            state,
            match.signal,
            float(roles[1]),
            FIELDS[int(topic.argmax())],
            match.strength,
            match.consolidation,
            grounding,
            action,
            confidence,
        )

    @torch.no_grad()
    def generate(self, question, *, gain=GAIN, enabled=True):
        # The parent executes the model's greedy generation. No evaluation
        # target, direct text completion or constrained token list is provided.
        response = self.read(question)
        row = super().generate(question, gain=gain, enabled=enabled)
        return dict(
            **row,
            grounded=enabled and response.evidence,
            action=response.action,
            decision_confidence=round(response.confidence, 5),
            strength=round(response.strength, 6),
        )


def load(name=NAME):
    if not name.isalnum() and name != NAME:
        raise ValueError("unexpected evidence checkpoint")
    path = STORE / (name + ".pt")
    report = json.loads((REPORT / ("train_" + name + ".json")).read_text(encoding="utf8"))
    if digest(path) != report["sha256"]:
        raise ValueError("evidence record mismatch")
    raw = torch.load(path, weights_only=True, map_location="cpu")
    rt, info, ledger = plastic_load(PARENT)
    if info["trace"] != report["parent"] or raw["schema"] != (ACTIONS, FIELDS):
        raise ValueError("parent or schema mismatch")
    status = Status(rt.net)
    expression = Expression()
    status.load_state_dict(raw["status"], strict=True)
    expression.load_state_dict(raw["expression"], strict=True)
    status.eval().requires_grad_(False)
    expression.eval().requires_grad_(False)
    info.update(evidence=report["sha256"])
    ledger.update(auxiliary=set(raw["inputs"]))
    return Evidence(rt.fw, rt.net, status, expression), info, ledger
