"""N1 perception, decaying concept traces and a recurrent decision over internal and external events."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .model import NatlifeConfig, NatlifeModel
from .timeline import segment_indices

SIGNALS = tuple(
    """lonely sad angry anxious happy relieved listen advice silence deny reason repeat
affection understand binary surprise role_keep role_exit identity companion greet other task_start task_fail
task_done imagine cat knight villain named see self_feel role_talk place_write place_ask time_write time_ask
self_remember correct hint topic idle""".split()
)
MOODS = ("neutral", "lonely", "sad", "angry", "anxious", "happy", "relieved")
ROLES = ("none", "cat", "knight", "villain", "named")
TRACKS = ("affect", "request", "actor", "question", "work", "episode", "focus")
CHANNELS = ("speak", "concept", "calendar", "recap", "quiet")
# Actions are observations at the next tick as well as outputs at this one.
MOVES = ("wait", "answer", "reflect", "plan", "compose", "inspect", "remember", "listen", "ask")
STYLES = tuple(
    """lonely sad angry anxious happy relieved listen advice silence deny reason repeat affection
understand yes no surprise role_keep role_exit identity companion greet other task_start task_fail
task_done imagine cat knight villain named see self_feel role_talk noted self_remember correct hint
topic uncertain check plan compose quiet recall reflect ask""".split()
)
N = len(SIGNALS)
D = 64
MAX_NAME = 8
CONFIG = NatlifeConfig(
    vocab_size=22024,
    d_model=D,
    n_layers=2,
    n_heads=4,
    n_kv_heads=2,
    max_seq_len=96,
    local_window_size=48,
    initial_experts=4,
    top_k=2,
    expert_hidden=112,
    shared_hidden=80,
)


class TurnEncoder(NatlifeModel):
    """Pool contextual and lexical states jointly. No text pattern lookup or prompt."""

    def __init__(self, config=CONFIG, events=0):
        super().__init__(config)
        self.state_adapter.requires_grad_(False)
        d = config.d_model
        self.pool = nn.Linear(d, 3)
        self.label = nn.Sequential(
            nn.Linear(d * 4, d * 2), nn.SiLU(), nn.Dropout(0.12), nn.Linear(d * 2, N)
        )
        self.name = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))

        self.events = events
        if events:
            self.incident = nn.Sequential(
                nn.Linear(d * 4, d * 3), nn.SiLU(), nn.Dropout(0.12), nn.Linear(d * 3, events)
            )

    def forward(self, ids, lengths, *, features=False, return_event=False):
        net = super().forward(ids, project_logits=False)
        h = net["hidden"]
        mask = torch.arange(ids.size(1), device=ids.device)[None, :] >= lengths[:, None]
        att = self.pool(h).masked_fill(mask[:, :, None], -100).transpose(1, 2).softmax(-1)
        pooled = (att @ h).flatten(1)
        bag = (self.tok_emb(ids) * (~mask)[:, :, None].to(h.dtype)).sum(1) / lengths.to(h.dtype).sqrt()[
            :, None
        ]
        x = torch.cat((pooled, bag * 8), 1)
        span = self.name(h).squeeze(-1).masked_fill(ids < 8, -100)
        if return_event and not self.events:
            raise ValueError("no event head")
        incident = (self.incident(x),) if return_event else ()
        if features:
            # Context and lexical blocks have different scales. Give each unit norm before mixing.
            key = F.normalize(
                torch.cat((F.normalize(pooled, dim=-1), F.normalize(bag, dim=-1)), 1), dim=-1
            )
            return self.label(x), span, key, *incident
        return self.label(x), span, net["aux_loss"], *incident

    def sense(self, ids, lengths, *, features=False, return_event=False):
        logits, span, key, *extra = self(ids, lengths, features=features, return_event=return_event)
        pos = segment_indices(span, MAX_NAME)
        name = F.pad(ids, (0, 1)).gather(1, pos)
        if features:
            return logits, name, key, *extra
        return logits.softmax(-1), name, *extra


@dataclass(frozen=True)
class Mind:
    traces: torch.Tensor
    previous: torch.Tensor
    hidden: torch.Tensor


@dataclass(frozen=True)
class Decision:
    mind: Mind
    gate: torch.Tensor
    update: torch.Tensor
    route: torch.Tensor
    mood: torch.Tensor
    role: torch.Tensor
    style: torch.Tensor
    move: torch.Tensor
    channel: torch.Tensor
    evidence: torch.Tensor


class Deliberation(nn.Module):
    """One recurrence for user signals, idle ticks and closed-loop action feedback."""

    def __init__(self, width=96):
        super().__init__()
        self.width = width
        self.key = nn.Linear(N, len(TRACKS))
        self.decay = nn.Parameter(torch.full((len(TRACKS),), -4.0))
        self.embed = nn.Linear(N, 24, bias=False)
        self.read = nn.Linear((len(TRACKS) + 1) * 24 + len(MOVES), width)
        self.recurrent = nn.GRUCell(width, width)
        self.routine = nn.Sequential(nn.Linear(width * 2, width), nn.SiLU(), nn.Linear(width, width))
        self.review = nn.Sequential(nn.Linear(width * 2, width), nn.SiLU(), nn.Linear(width, width))
        self.route = nn.Linear(width * 2, 1)
        self.joint = nn.LayerNorm(width)
        self.outputs = nn.ModuleList(
            [
                nn.Linear(width, len(options))
                for options in (MOODS, ROLES, STYLES, MOVES, CHANNELS, TRACKS)
            ]
        )

    def start(self, batch=1):
        zeros = self.decay.new_zeros
        return Mind(zeros(batch, len(TRACKS), N), zeros(batch, len(MOVES)), zeros(batch, self.width))

    def forward(self, signal, state, ablate="", *, affect=None):
        if ablate not in ("", "focus", "concept", "affect", "feedback", "state", "review", "routine"):
            raise ValueError("unknown ablation")
        gate = self.key(signal)
        observation = signal[:, None, :]
        if affect is not None:
            # A concurrent second observation without advancing the clock or actor state.
            slot = TRACKS.index("affect")
            alternative = self.key(affect)
            # Avoid zero-width slices when affect is the first track on DirectML.
            select = (torch.arange(len(TRACKS), device=signal.device) == slot)[None, :]
            gate = torch.where(select, alternative, gate)
            observation = torch.where(select[:, :, None], affect[:, None, :], observation)
        write = gate.sigmoid().unsqueeze(-1)
        keep = (1 - write) * (-F.softplus(self.decay)).exp()[None, :, None]
        traces = state.traces * keep + write * observation
        if ablate in ("focus", "affect", "concept"):
            include = torch.ones_like(traces)
            if ablate == "concept":
                include[:, :-1] = 0
            else:
                include[:, TRACKS.index(ablate)] = 0
            traces = traces * include
        previous = state.previous if ablate != "feedback" else torch.zeros_like(state.previous)
        h = state.hidden if ablate != "state" else torch.zeros_like(state.hidden)
        joined = self.embed(torch.cat((signal[:, None], traces), 1)).flatten(1)
        x = F.silu(self.read(torch.cat((joined, previous), 1)))
        if x.device.type == "privateuseone":
            # Same GRU parameters for a device without a fused GRUCell kernel.
            g = self.recurrent
            ir, iz, inn = F.linear(x, g.weight_ih, g.bias_ih).chunk(3, -1)
            hr, hz, hn = F.linear(h, g.weight_hh, g.bias_hh).chunk(3, -1)
            new = (inn + (ir + hr).sigmoid() * hn).tanh()
            hidden = new + (iz + hz).sigmoid() * (h - new)
        else:
            hidden = self.recurrent(x, h)
        z = torch.cat((x, hidden), -1)
        mix = self.route(z)
        w = mix.sigmoid()
        if ablate == "review":
            w = torch.zeros_like(w)
        if ablate == "routine":
            w = torch.ones_like(w)
        out = self.joint(x + (1 - w) * self.routine(z) + w * self.review(z))
        mood, role, style, move, channel, evidence = [head(out) for head in self.outputs]
        return Decision(
            Mind(traces, move.softmax(-1), hidden),
            gate,
            keep.squeeze(-1),
            mix,
            mood,
            role,
            style,
            move,
            channel,
            evidence,
        )


def attribution(previous, decision, limit=256):
    """Propagate the exact coefficients used in the learned memory writes."""
    current = decision.gate.sigmoid().unsqueeze(-1)
    if previous is None:
        return current
    return torch.cat((previous * decision.update[:, :, None], current), -1)[:, :, -limit:]
