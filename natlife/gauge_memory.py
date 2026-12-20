"""Learn reliability of simulated readouts from later observations, without task labels."""

from dataclasses import dataclass, replace
from math import isfinite

import torch
from torch import nn
from torch.nn import functional as F

from .action_world import DEVICES, INPUTS, Sensor

# Each observable readout has one potential reliability parameter. Missing values have no slot.
READOUTS = tuple((name, level) for name in DEVICES for level in INPUTS["resource"][1:])
PRIOR = 2.6
BOUND = 4.0
RATE = 2.0


@dataclass(frozen=True)
class Evidence:
    object: str
    level: str
    matches: bool
    source: str
    point: int


@dataclass(frozen=True)
class Prediction:
    """Follow one original reading until one independent measurement resolves it."""

    object: str
    level: str
    attempts: int = 0

    @classmethod
    def begin(cls, observation):
        if observation.event == "goal" and (observation.object, observation.resource) in READOUTS:
            return cls(observation.object, observation.resource)
        return None

    def observe(self, event: Sensor, index: int):
        if event.event in ("cancel", "goal"):
            return None, None
        if event.object != self.object:
            return self, None
        if event.event == "refill":
            # A refill destroys information about the original state.
            return None, None
        if event.event == "attempt":
            if self.attempts or event.actor != "self":
                return None, None
            return replace(self, attempts=1), None
        if self.attempts and event.event in ("receipt", "audit"):
            if event.value not in ("ran", "blocked") or event.actor == "other":
                return None, None
            # After a cycle even a successful device is empty. Read the recorded outcome.
            truth = "ready" if event.value == "ran" else "empty"
        elif not self.attempts and event.event == "audit" and event.resource in ("empty", "ready"):
            truth = event.resource
        else:
            # Testimony, internal reviews, chatter or an unpaired receipt are never lessons.
            return self, None
        return None, Evidence(self.object, self.level, truth == self.level, event.event, index)


class GaugeMemory(nn.Module):
    """Sparse local log-odds, trained by one online cross-entropy step per verified readout."""

    def __init__(self):
        super().__init__()
        self.logits = nn.ParameterDict()
        self.counts = {}

    def snapshot(self):
        # Only numeric model state. Do not include chat, case IDs, outcomes or model replies.
        return {k: [float(x.detach()), self.counts[k]] for k, x in self.logits.items()}

    @classmethod
    @torch.inference_mode(False)
    def restore(cls, data):
        if not isinstance(data, dict) or len(data) > len(READOUTS):
            raise ValueError("invalid calibration size")
        result = cls()
        for k, row in data.items():
            if (
                k not in {str(i) for i in range(len(READOUTS))}
                or not isinstance(row, list)
                or len(row) != 2
            ):
                raise ValueError("invalid calibration entry")
            value, count = row
            if type(value) not in (float, int) or not -BOUND <= value <= BOUND or not isfinite(value):
                raise ValueError("invalid calibration value")
            if type(count) is not int or not 1 <= count <= 1000000000:
                raise ValueError("invalid calibration count")
            result.logits[k] = nn.Parameter(torch.tensor(float(value)))
            result.counts[k] = count
        return result

    @torch.inference_mode(False)
    @torch.enable_grad()
    def update(self, evidence):
        slot = str(READOUTS.index((evidence.object, evidence.level)))
        # A previously reliable channel does not need a personal parameter until it errs.
        if slot not in self.logits:
            if evidence.matches:
                return None
            self.logits[slot] = nn.Parameter(torch.tensor(PRIOR))
            self.counts[slot] = 0
        z = self.logits[slot]
        want = z.new_tensor(float(evidence.matches))
        loss = F.binary_cross_entropy_with_logits(z, want)
        (grad,) = torch.autograd.grad(loss, z)
        before = float(z.detach().sigmoid())
        with torch.no_grad():
            z.sub_(RATE * grad).clamp_(-BOUND, BOUND)
        self.counts[slot] = min(1000000000, self.counts[slot] + 1)
        return dict(
            readout=slot,
            observed=evidence.source,
            position=evidence.point,
            matches=evidence.matches,
            before=before,
            after=float(z.detach().sigmoid()),
            updates=self.counts[slot],
            loss=float(loss.detach()),
        )

    def forward(self, ids, features):
        # Soften the goal's resource embedding toward "unobserved" when reliability falls.
        # Neither the identity of any simulator scenario nor a policy action is an input.
        if not self.logits:
            return features
        goal = ids[..., 0].eq(INPUTS["event"].index("goal")).to(features.dtype)
        gate = torch.ones_like(goal)
        for key, z in self.logits.items():
            name, level = READOUTS[int(key)]
            selected = ids[..., 1].eq(INPUTS["object"].index(name)).to(features.dtype)
            selected = selected * ids[..., -1].eq(INPUTS["resource"].index(level)).to(features.dtype)
            gate = gate - goal * selected * (1 - torch.sigmoid(4.0 * z))
        n = len(INPUTS["resource"])
        original = features[..., -n:]
        softened = torch.cat(
            (
                1 - gate[..., None] + gate[..., None] * original[..., :1],
                gate[..., None] * original[..., 1:],
            ),
            dim=-1,
        )
        return torch.cat((features[..., :-n], softened), dim=-1)


class AdaptiveAgency(nn.Module):
    """The frozen policy is shared. Each conversation owns only its small calibration layer."""

    def __init__(self, policy, memory):
        super().__init__()
        self.policy = policy
        self.memory = memory

    def forward(self, ids, ablate=""):
        return self.policy(ids, ablate=ablate, calibration=self.memory)
