"""N1 episodic reader. Keys are written once, then queried with short focus and concept attention."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

SYMBOLS = 22024
DIM = 64
LENGTH = 12
OUTCOMES = ("ordinary", "missing", "single", "pair")


@dataclass(frozen=True)
class Trace:
    key: torch.Tensor
    tokens: torch.Tensor
    valid: torch.Tensor
    priority: torch.Tensor


@dataclass(frozen=True)
class Read:
    kind: torch.Tensor
    start: torch.Tensor
    length: torch.Tensor
    salience: torch.Tensor
    heads: torch.Tensor
    mix: torch.Tensor


class Local(nn.Module):
    def __init__(self, d, width):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.window = nn.Conv1d(d, d * 2, width, padding=width // 2)
        self.out = nn.Linear(d, d)

    def forward(self, x, valid):
        h = self.norm(x) * valid[..., None].to(x.dtype)
        a, g = self.window(h.transpose(1, 2)).transpose(1, 2).chunk(2, -1)
        return x + self.out(a * g.sigmoid())


class Facts(nn.Module):
    """No transcript replay or textual prompt. Two answer heads can point to different sources."""

    def __init__(self, d=DIM):
        super().__init__()
        self.d = d
        self.emb = nn.Embedding(SYMBOLS, d, padding_idx=0)
        self.local = nn.ModuleList([Local(d, w) for w in (3, 5, 5)])
        self.norm = nn.LayerNorm(d)
        self.summary = nn.Linear(d, 4)
        self.qmap = nn.Sequential(
            nn.Linear(d * 4, d * 2), nn.SiLU(), nn.Linear(d * 2, d), nn.LayerNorm(d)
        )
        self.salience = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        self.compare = nn.Linear(d, d // 2)
        self.m_local = nn.Linear(d, d)
        self.q_local = nn.Linear(d, d)
        self.link = nn.Linear(d + 1, d)
        self.combine = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.LayerNorm(d))
        self.in_sentence = nn.Linear(d, 3)
        self.fuse = nn.Linear(d * 3, d)
        self.lag = nn.Linear(4, d)
        self.lateral = nn.Linear(d, 3 * d)
        self.out = nn.LayerNorm(d)
        self.short = nn.Linear(d, d)
        self.route = nn.Linear(d, 3)
        self.experts = nn.ModuleList(
            [nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d)) for _ in range(3)]
        )
        self.select = nn.Linear(d, d)
        self.qa = nn.Linear(d, d)
        self.starts = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 2))
        self.lengths = nn.Linear(d, 2 * LENGTH)
        self.status = nn.Sequential(
            nn.Linear(d * 3, d * 2), nn.SiLU(), nn.Dropout(0.08), nn.Linear(d * 2, len(OUTCOMES))
        )

    def write(self, ids):
        valid = ids >= 8
        x = self.emb(ids)
        for layer in self.local:
            x = layer(x, ids != 0)
        key = self.norm(x)
        keep = self.salience(key).squeeze(-1).masked_fill(~valid, -10000.0)
        return Trace(key, ids, valid, keep)

    def read(self, m, q, lag, *, ablate=""):
        # m.key is batch x turns x candidate positions x embedding.
        b, t, w, d = m.key.shape
        tokens = m.tokens.reshape(b, t * w)
        rows = m.key.reshape(b, t * w, d)
        qatt = self.summary(q.key).masked_fill(~q.valid[..., None], -10000.0).transpose(1, 2).softmax(-1)
        query = self.qmap((qatt @ q.key).flatten(1))
        similarity = self.compare(rows) @ self.compare(q.key).transpose(1, 2) * (d // 2) ** -0.5
        exact = (tokens[:, :, None] == q.tokens[:, None, :]).to(rows.dtype)
        if ablate in ("link", "concept"):
            exact = exact * 0
        att = (similarity + 3.0 * exact).masked_fill(~q.valid[:, None], -10000.0).softmax(-1)
        cue = torch.cat((att @ q.key, (att * exact).sum(-1, keepdim=True)), dim=-1)
        if ablate == "concept":
            cue = cue * 0
            query = query * 0
        combined = F.silu(self.m_local(rows) + self.q_local(query)[:, None] + self.link(cue))
        combined = self.combine(combined).reshape(b, t, w, d)
        weights = (
            self.in_sentence(combined)
            .masked_fill(~m.valid[..., None], -10000.0)
            .transpose(-1, -2)
            .softmax(-1)
        )
        scene = self.fuse((weights @ combined).flatten(2))
        present = m.valid.any(-1)
        delay = lag.to(rows.dtype)
        time = torch.stack(
            (delay.eq(0).to(rows.dtype), 1 / (1 + delay), (1 + delay).log(), (-delay * 0.33).exp()), -1
        )
        if ablate == "focus":
            time = time * 0
        scene = scene + self.lag(time) + query[:, None]

        def multi(x):
            return x.reshape(b, t, 4, d // 4).transpose(1, 2)

        a, k, v = [multi(x) for x in self.lateral(scene).chunk(3, -1)]
        links = (
            ((a @ k.transpose(-1, -2)) * (d // 4) ** -0.5)
            .masked_fill(~present[:, None, None], -10000.0)
            .softmax(-1)
        )
        association = (links @ v).transpose(1, 2).reshape(b, t, d)
        if ablate in ("association", "concept"):
            association = association * 0
        z = self.out(scene + self.short(association))
        mix = self.route(z).softmax(-1)
        if ablate == "mix":
            mix = torch.ones_like(mix) / 3.0
        z = z + (mix[..., None] * torch.stack([e(z) for e in self.experts], -2)).sum(-2)
        # The source position and the span length are learned, including the order of paired replies.
        item = F.silu(combined + self.select(z)[:, :, None] + self.qa(query)[:, None, None])
        starts = (
            self.starts(item).masked_fill(~m.valid[..., None], -10000.0).flatten(1, 2).transpose(1, 2)
        )
        lengths = self.lengths(item).reshape(b, t * w, 2, LENGTH).transpose(1, 2)
        belief = starts.softmax(-1)
        context = (belief @ item.flatten(1, 2)).flatten(1)
        kind = self.status(torch.cat((query, context), -1))
        return Read(kind, starts, lengths, m.priority, links, mix)

    def forward(self, records, question, lag, ablate=""):
        b, t, w = records.shape
        flat = self.write(records.reshape(b * t, w))
        mem = Trace(*(x.reshape(b, t, *x.shape[1:]) for x in vars(flat).values()))
        return self.read(mem, self.write(question), lag, ablate=ablate)


def fact_loss(out, kind, starts, lengths):
    b, _, n = out.start.shape
    active = starts >= 0
    count = F.cross_entropy(out.kind, kind)
    which = F.cross_entropy(
        out.start.flatten(0, 1), starts.flatten(), reduction="none", ignore_index=-1
    ).sum() / active.sum().clamp_min(1)
    target = out.length.gather(2, starts.clamp_min(0)[:, :, None, None].expand(b, 2, 1, LENGTH)).squeeze(
        2
    )
    size = F.cross_entropy(
        target.flatten(0, 1), lengths.flatten(), reduction="none", ignore_index=-1
    ).sum() / active.sum().clamp_min(1)
    # Learn to retain useful anchors before the future query is known.
    logits = out.salience.reshape(b, n)
    gold = (starts[:, :, None] == torch.arange(n, device=kind.device)).any(1).float()
    valid = (logits > -1000) & (kind >= 2)[:, None]
    priority = F.binary_cross_entropy_with_logits(
        logits, gold, pos_weight=logits.new_tensor(12.0), reduction="none"
    )
    priority = (priority * valid).sum() / valid.sum().clamp_min(1)
    return count + which + 0.65 * size + 0.18 * priority


def load_facts(name="n1_facts"):
    from .neural_dialogue import restore

    state = restore(name)
    if state["outcomes"] != OUTCOMES or state["length"] != LENGTH:
        raise ValueError("fact interface mismatch")
    model = Facts(state["d"])
    model.load_state_dict(state["model"])
    return model.eval()
