"""Combine two neural concept experts within one N1 model. No textual routing rules."""

import json
import random
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .concept_model import ConceptNatlife, Concepts, blend
from .concept_train import CONFIG, MOODS, ROOT, Sample, batch, diverse, tokens
from .continual import digest
from .depth_train import depth_case
from .idle_train import episode
from .turn_curriculum import natural_sample


@dataclass
class Channels:
    context: Concepts
    revision: Concepts

    @property
    def key(self):
        return self.context.key


class MemoryMixture(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.adaptive = self.conflict = True
        self.context = ConceptNatlife(config, log_age=True, lexical=True, adaptive=True)
        self.revision = ConceptNatlife(config, log_age=True, lexical=True, adaptive=True, conflict=True)
        self.revision.tok_emb.weight = self.context.tok_emb.weight
        self.revision.lm_head.weight = self.context.tok_emb.weight
        self.mix = nn.Sequential(nn.Linear(config.d_model * 2, 32), nn.SiLU(), nn.Linear(32, 1))

    @property
    def tok_emb(self):
        return self.context.tok_emb

    @property
    def decay(self):
        return self.context.decay

    def remember(self, ids, lengths, state=None, limit=256):
        return Channels(
            *(
                expert.remember(ids, lengths, getattr(state, name, None), limit)
                for name, expert in (("context", self.context), ("revision", self.revision))
            )
        )

    def forward(self, query, lengths, *, memory, ablate=""):
        first = self.context(query, lengths, memory=memory.context, ablate=ablate)
        other = self.revision(query, lengths, memory=memory.revision, ablate=ablate)
        strength = self.mix(torch.cat((first["query_state"], other["query_state"]), -1))
        weight = strength.sigmoid()
        out = {
            key: blend(v, other[key], weight if v.ndim == 2 else weight[:, :, None])
            for key, v in first.items()
            if v.ndim >= 2
        }
        out.update(aux=first["aux"] + other["aux"], strength=strength)
        return out


def train():
    from .concept_eval import load

    torch.set_num_threads(4)
    torch.manual_seed(271)
    rng = random.Random(271)
    m = MemoryMixture(CONFIG)
    path = ROOT / "adapters" / "n1_mixture.pt"
    record = dict(seed=271, steps=240, rows=5760, experts={}, log=[])
    for key, name in (("context", "n1_depth"), ("revision", "n1_bind")):
        src = ROOT / "adapters" / (name + ".pt")
        weights = load(src)
        if key == "revision":
            assert torch.equal(m.tok_emb.weight, weights.tok_emb.weight)
        getattr(m, key).load_state_dict(weights.state_dict())
        getattr(m, key).requires_grad_(False)
        record["experts"][key] = digest(src)
    opt = torch.optim.AdamW(m.mix.parameters(), lr=0.003)
    for step in range(1, record["steps"] + 1):
        n = rng.choice([8, 10, 12, 16])
        samples = [
            episode(rng, n, stale=rng.random() < 0.15, varied=True)
            if i < 12
            else depth_case(rng, n)
            if i < 16
            else diverse(rng, n - 8)
            if i < 20
            else natural_sample(rng, n, Sample, MOODS, tokens, True)
            for i in range(24)
        ]
        x, l, q, ql = batch(samples)
        out = m(q, ql, memory=m.remember(x, l))
        y = torch.tensor([tokens(s.target)[0] for s in samples])
        # Continuity with established capabilities under explicit queries, including moods.
        specialty = torch.tensor([[float(s.kind == "idle")] for s in samples])
        loss = F.cross_entropy(out["logits"], y) + 0.4 * F.binary_cross_entropy_with_logits(
            out["strength"], specialty
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step == 1 or step % 40 == 0:
            row = dict(
                step=step,
                loss=loss.item(),
                weights=[float(v.detach().mean()) for v in out["strength"].sigmoid().chunk(2)],
            )
            record["log"].append(row)
            print(row, flush=True)
    torch.save(dict(config=asdict(CONFIG), model=m.state_dict(), mixture=True), path)
    record.update(
        sha256=digest(path),
        parameters=sum(p.numel() for p in m.parameters()),
        trainable=sum(p.numel() for p in m.mix.parameters()),
    )
    (ROOT / "results" / "train_n1_mixture.json").write_text(
        json.dumps(record, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    train()
