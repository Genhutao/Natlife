"""A multi-resolution recurrent N1 code writer.

A bag of local character features is shared across question spans. The
decoder re-reads these spans at every micro-syntax boundary. A second
path predicts arity, argument use and expression frequencies without
access to the expected program or decoder state.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .induction_codec import ARGS, DIM
from .program_model import PAD, UNK


class Induction(nn.Module):
    def __init__(self, inputs, outputs, d=144):
        super().__init__()
        self.spelling = nn.EmbeddingBag(inputs, 96, mode="sum", padding_idx=0)
        self.inp = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, d), nn.SiLU(), nn.Linear(d, d))
        self.position = nn.Linear(3, d)
        self.local = nn.Conv1d(d, d, 3, padding=1)
        self.balance = nn.LayerNorm(d)
        self.focus = nn.Linear(d, 4)
        self.state = nn.Sequential(
            nn.Linear(4 * d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d), nn.LayerNorm(d)
        )
        self.arity = nn.Linear(d, ARGS)
        self.roles = nn.Linear(d, DIM)
        self.presence = nn.Linear(d, outputs)
        self.control = nn.Linear(ARGS + DIM, d)
        self.ctx = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d * 2))
        self.symbol = nn.Embedding(outputs, 80, padding_idx=PAD)
        self.recurrent = nn.LSTM(80 + d, d, num_layers=2, batch_first=True)
        self.attend = nn.Linear(d, d)
        self.write = nn.Sequential(nn.Linear(3 * d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))
        self.output = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, outputs))
        self.trust = nn.Linear(d, 1)
        nn.init.normal_(self.spelling.weight, std=0.14)
        nn.init.constant_(self.trust.bias, -1.5)

    def read(self, index, offsets, mask):
        b, n = mask.shape
        x = self.spelling(index, offsets).reshape(b, n, -1)
        u = self.inp(F.dropout(x, 0.08, self.training))
        count = mask.long().sum(1, keepdim=True).clamp_min(1)
        pos = mask.float().cumsum(1)
        coords = torch.stack((pos / count, pos.eq(1).float(), pos.eq(count).float()), -1)
        u = (u + self.position(coords)) * mask[..., None]
        h = self.balance(u + F.silu(self.local(u.transpose(1, 2)).transpose(1, 2)))
        views = self.focus(h).transpose(1, 2).masked_fill(~mask[:, None], -1e4).softmax(-1) @ h
        plan = self.state(views.flatten(1))
        arity = self.arity(plan)
        roles = self.roles(plan)
        hint = self.presence(plan)
        summary = plan + self.control(torch.cat((arity.softmax(-1), roles.sigmoid()), -1))
        key, value = self.ctx(h).chunk(2, -1)
        return F.dropout(summary, 0.055, self.training), key, value, mask, hint, arity, roles

    def write_tokens(self, memory, previous, state=None):
        summary, key, value, mask, hint, _, _ = memory
        x = torch.cat((self.symbol(previous), summary[:, None].expand(-1, previous.size(1), -1)), -1)
        hidden, state = self.recurrent(x, state)
        logits = self.attend(hidden) @ key.transpose(1, 2) / hidden.size(-1) ** 0.5
        selected = logits.masked_fill(~mask[:, None], -1e4).softmax(-1) @ value
        fused = hidden + self.write(torch.cat((hidden, selected, selected * hidden), -1))
        # Keep the question-only prior soft. The writer can emit a symbol
        # absent from the high-level plan when a new detail is necessary.
        prior = F.logsigmoid(hint)
        return self.output(fused) + self.trust(hidden).sigmoid() * prior[:, None], state

    def loss(self, question, program, argc, roles):
        memory = self.read(*question)
        prior, arity, tags = memory[-3:]
        prev = program[:, :-1]
        target = program[:, 1:]
        damaged = prev.masked_fill(
            (torch.rand_like(prev, dtype=torch.float) < 0.065) & (prev > UNK), UNK
        )
        logits, _ = self.write_tokens(memory, damaged)
        mask = target.ne(PAD)
        active = logits[mask]
        truth = target[mask]
        codeloss = F.cross_entropy(active, truth)
        roleloss = F.binary_cross_entropy_with_logits(tags, roles)
        arityloss = F.cross_entropy(arity, argc)
        uses = torch.zeros_like(prior).scatter_(1, target, 1.0)
        presence = F.binary_cross_entropy_with_logits(
            prior[:, 4:], uses[:, 4:], pos_weight=uses.new_tensor(6.0)
        )
        # Give competing continuations a direct gradient even when all
        # the scaffolding on either side is predictable.
        with torch.no_grad():
            match = logits.argmax(-1).eq(target) | ~mask
            ok = match.all(1).sum().item()
            errors = int((~match).sum())
        conf = F.log_softmax(active, -1).gather(1, truth[:, None])
        rare = (-conf * (1.0 - conf.detach().exp())).mean()
        return codeloss + 0.24 * rare + 0.18 * arityloss + 0.27 * roleloss + 0.39 * presence, ok, errors

    @torch.inference_mode()
    def best(self, questions, limit=240):
        memory = self.read(*questions)
        state = None
        previous = questions[0].new_full((len(memory[0]), 1), 1)
        done = previous[:, 0].eq(0)
        result = []
        for _ in range(limit):
            logits, state = self.write_tokens(memory, previous, state)
            logits[:, :, 0:2] = -1e4
            logits[:, :, 3] = -1e4
            previous = logits[:, -1].argmax(-1, keepdim=True)
            previous[done] = 0
            result.append(previous[:, 0])
            done = done | previous[:, 0].eq(2)
            if done.all():
                break
        return torch.stack(result, 1), memory[-2].argmax(-1)
