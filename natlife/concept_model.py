"""N1 neural turn memory. No strings, relation tags, retrieved text or source labels at inference."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .model import NatlifeConfig, NatlifeModel
from .sparse_core import NatlifeSparseConfig, NatlifeSparseFFN


def blend(a, b, w):
    if a.device.type == "privateuseone":
        return a + (b - a) * w
    return torch.lerp(a, b, w)


@dataclass
class Concepts:
    key: torch.Tensor
    value: torch.Tensor
    # One scalar per trace for write reliability and another for transient focus.
    evidence: torch.Tensor
    salience: torch.Tensor

    def append(self, new, limit=256):
        if limit < 1:
            raise ValueError("positive capacity required")
        return Concepts(
            *(
                torch.cat((getattr(self, k), getattr(new, k)), dim=1)[:, -limit:]
                for k in ("key", "value", "evidence", "salience")
            )
        )


class ConceptNatlife(NatlifeModel):
    """Input shape [batch, turns, tokens]. All turns share the same causal trunk."""

    def __init__(
        self, config: NatlifeConfig, *, log_age=False, lexical=False, adaptive=False, conflict=False
    ):
        super().__init__(config)
        self.log_age = log_age
        d = config.d_model
        self.pool = nn.Linear(d, 2)
        self.write = nn.Linear(d, 2)
        self.read = nn.Linear(d, 3)
        self.decay = nn.Parameter(torch.tensor([0.2, -1.2]))
        self.sharpness = nn.Parameter(torch.tensor(2.6))
        self.null = nn.Parameter(torch.randn(d) * 0.02)
        self.null_value = nn.Parameter(torch.randn(d) * 0.02)
        self.focus_floor = nn.Parameter(torch.zeros(()))
        self.behavior = NatlifeSparseFFN(
            NatlifeSparseConfig(
                d_model=d,
                expert_hidden=2 * d,
                shared_hidden=d,
                num_experts=config.initial_experts,
                top_k=config.top_k,
            )
        )
        self.affect = nn.Linear(2 * d, d)
        self.temperature = nn.Parameter(torch.tensor(3.1))
        self.adaptive = adaptive
        if adaptive:
            self.support = nn.Sequential(nn.Linear(6, 16), nn.SiLU(), nn.Linear(16, 2))
        self.conflict = conflict
        if conflict:
            # Estimate when a later write contradicts, supersedes or reinforces an older one.
            self.interference = nn.Sequential(nn.Linear(6, 24), nn.SiLU(), nn.Linear(24, 1))
            nn.init.zeros_(self.interference[-1].weight)
            nn.init.zeros_(self.interference[-1].bias)
        self.lexical = lexical
        if lexical:
            self.empty_bias = nn.Parameter(torch.tensor(3.0))
            self.carry = nn.Linear(d, 1)
            nn.init.constant_(self.carry.bias, -4)

    @torch.no_grad()
    def share_subwords(self, tokenizer):
        """Lexical initialization from shared BPE fragments, no entity dictionary."""
        ids = {tokenizer.decode([i]): i for i in range(self.config.vocab_size)}
        out = self.tok_emb.weight
        source = out.clone()
        for word, index in ids.items():
            if 3 <= len(word) <= 6 and "�" not in word:
                fragments = [ids[k] for k in (word[:-1], word[1:]) if k in ids]
                if fragments:
                    out[index].copy_(0.35 * source[index] + source[fragments].mean(0))

    def encode(self, ids, lengths, *, return_hidden=False):
        b, n, t = ids.shape
        if lengths.shape != (b, n) or (lengths < 1).any() or (lengths > t).any():
            raise ValueError("one valid length per turn required")
        out = super().forward(ids.reshape(b * n, t), project_logits=False)
        x = out["hidden"].view(b, n, t, -1)
        mask = torch.arange(t, device=ids.device) >= lengths[..., None]
        pool = self.pool(x).transpose(-2, -1).masked_fill(mask.unsqueeze(-2), -1e4)
        # Identity content travels through the tied lexical space. Selection uses contextual states.
        content = F.normalize(self.tok_emb(ids), dim=-1)
        key, value = (pool.softmax(-1) @ content).unbind(-2)
        end = x.gather(2, (lengths - 1)[..., None, None].expand(-1, -1, 1, x.size(-1))).squeeze(2)
        evidence, salience = self.write(end).unbind(-1)
        encoded = Concepts(key, value, evidence, salience), end, out["aux_loss"]
        return (*encoded, x) if return_hidden else encoded

    def remember(self, ids, lengths, state=None, limit=256):
        if limit < 1 or ids.size(1) > limit:
            raise ValueError("turn batch exceeds capacity")
        new, end, _ = self.encode(ids, lengths)
        if self.lexical:
            prev = new.key[:, :1] if state is None else state.key[:, -1:]
            bound = []
            for key, gate in zip(new.key.split(1, 1), self.carry(end).sigmoid().split(1, 1)):
                prev = blend(key, prev, gate)
                bound.append(prev)
            new.key = torch.cat(bound, dim=1)
        return new if state is None else state.append(new, limit)

    def reconcile(self, memory, keys, age):
        # The newest trace has no successor. Evaluate only within a single session.
        cosine = keys @ keys.transpose(-2, -1)
        v = F.normalize(memory.value, dim=-1)
        features = [cosine, v @ v.transpose(-2, -1)]
        for values in (memory.evidence, memory.salience):
            x = (values * 0.1).tanh()
            features.extend([x.unsqueeze(-1).expand_as(cosine), x.unsqueeze(1).expand_as(cosine)])
        score = self.interference(torch.stack(features, -1)).squeeze(-1)
        later = age[:, None] > age[None, :]
        # The strongest revision competes with retaining the original evidence.
        return -12 * score.sigmoid().masked_fill(~later, 0).amax(-1)

    def forward(self, query, lengths, *, memory: Concepts, ablate=""):
        if ablate not in ("", "focus", "concept", "hop", "decay", "affect", "conflict"):
            raise ValueError("unknown ablation")
        current, hidden, aux = self.encode(query[:, None, :], lengths[:, None])
        h = hidden[:, 0]
        use_focus, second, express = self.read(h).unbind(-1)
        keys = F.normalize(memory.key, dim=-1)
        age = torch.arange(keys.size(1) - 1, -1, -1, dtype=h.dtype, device=h.device)
        transient, slow = F.softplus(self.decay).unbind()
        if ablate == "decay":
            transient = slow = 0
        distance = age.log1p() if self.log_age else age
        focus_scores = torch.cat(
            (memory.salience - age * transient, self.focus_floor.expand(len(h), 1)), 1
        )
        null = F.normalize(self.null, dim=0).expand(len(h), 1, -1)
        focused = (focus_scores.softmax(-1).unsqueeze(1) @ torch.cat((keys, null), 1)).squeeze(1)
        if ablate == "focus":
            focused = null[:, 0]
        q = blend(current.key[:, 0], focused, use_focus.sigmoid()[:, None])
        values = torch.cat((memory.value, F.normalize(self.null_value, dim=0).expand(len(h), 1, -1)), 1)

        bias = memory.evidence - distance * slow
        if self.conflict and ablate != "conflict":
            bias = bias + self.reconcile(memory, keys, age)

        def attend(cue):
            similarity = (keys * F.normalize(cue, dim=-1)[:, None]).sum(-1)
            scores = self.sharpness.exp().clamp(max=70) * similarity + bias
            blank = (null[:, 0] * F.normalize(cue, dim=-1)).sum(-1, keepdim=True)
            if self.lexical:
                blank = blank * self.sharpness.exp().clamp(max=70) + self.empty_bias
            else:
                blank = blank * self.sharpness.exp().clamp(max=70)
            scores = torch.cat((scores, blank), 1)
            weights = scores.softmax(-1)
            result = (weights[:, :, None] * values).sum(1)
            if ablate == "concept":
                result = torch.zeros_like(result)
            return result, scores

        v1, s1 = attend(q)
        v2, s2 = attend(v1)
        content = v1 if ablate == "hop" else blend(v1, v2, second.sigmoid()[:, None])
        extra = {}
        if self.adaptive:
            # Learn to abstain or retrieve another hop using evidence margins, not keyword rules.
            v3, s3 = attend(v2)
            margins = [scores[:, :-1].amax(-1) - scores[:, -1] for scores in (s1, s2, s3)]
            reliability = self.support(torch.stack([*margins, use_focus, second, express], 1))
            enough, deeper = reliability.sigmoid().unbind(-1)
            if ablate != "hop":
                content = blend(content, v3, deeper[:, None])
            if ablate != "concept":
                content = blend(values[:, -1], content, enough[:, None])
            extra = dict(third=s3, support=reliability)
        mood = torch.zeros_like(content) if ablate == "affect" else content
        behavior, regularizer = self.behavior(self.affect(torch.cat((h, mood * h.shape[-1] ** 0.5), -1)))
        output = blend(
            F.normalize(content, dim=-1), F.normalize(behavior, dim=-1), express.sigmoid()[:, None]
        )
        # Read the bridge entity from the matched source as well as the incoming cue.
        bridge = (s2.softmax(-1)[:, :-1, None] * keys).sum(1)
        logits = F.linear(F.normalize(output, dim=-1), F.normalize(self.lm_head.weight, dim=-1))
        return dict(
            logits=logits * self.temperature.exp().clamp(max=80),
            latent=output,
            traces=torch.stack((q, v1, v2, v3 if self.adaptive else v2, bridge), 1),
            query_state=h,
            first=s1,
            second=s2,
            focus=focus_scores,
            decisions=torch.stack((use_focus, second, express), 1),
            aux=aux + regularizer,
            **extra,
        )
