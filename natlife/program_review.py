"""Learn program consistency from teaching examples and corruptions, then search neural paths."""

import torch
from torch import nn
from torch.nn import functional as F

from .program_model import BOS, EOS, PAD


class Review(nn.Module):
    def __init__(self, vocab, d=64):
        super().__init__()
        self.embed = nn.Embedding(vocab, d, padding_idx=PAD)
        self.conv = nn.ModuleList([nn.Conv1d(d, d, 3, padding=r, dilation=r) for r in (1, 2, 4, 8)])
        self.norm = nn.ModuleList([nn.LayerNorm(d) for _ in self.conv])
        self.token = nn.Linear(d, 1)
        self.focus = nn.Linear(d, 3)
        self.whole = nn.Sequential(nn.Linear(d * 3, d), nn.SiLU(), nn.Linear(d, 1))
        self.args = nn.Linear(d * 3, 8)

    def forward(self, ids):
        mask = ids.eq(PAD)
        x = self.embed(ids)
        for layer, norm in zip(self.conv, self.norm, strict=True):
            h = norm(x).masked_fill(mask[:, :, None], 0)
            if ids.device.type == "privateuseone" and layer.dilation[0] > 1:
                # Use equivalent slices if the device backend lacks dilated 1D kernels.
                r = layer.dilation[0]
                z = F.pad(h, (0, 0, r, r))
                u = (
                    sum(
                        F.linear(z[:, i * r : i * r + ids.size(1)], layer.weight[:, :, i])
                        for i in range(3)
                    )
                    + layer.bias
                )
            else:
                u = layer(h.transpose(1, 2)).transpose(1, 2)
            x = x + F.silu(u)
        w = self.focus(x).masked_fill(mask[:, :, None], -1000.0).transpose(1, 2).softmax(-1)
        pooled = (w @ x).flatten(1)
        token = self.token(x).squeeze(-1)
        return self.whole(pooled).squeeze(-1), token, self.args(pooled)


@torch.inference_mode()
def beam(program, questions, *, width=12, limit=384):
    """Keep a fixed number of complete or live prefixes, using only neural token scores."""
    from .timeline import batch_text

    device = program.tok_emb.weight.device
    mem, _, plan = program.planning(*batch_text(questions, device))
    if not 1 <= width < len(program.words) or limit < 1:
        raise ValueError("invalid search limits")
    b = len(questions)
    mem = tuple(x.repeat_interleave(width, 0) for x in mem)
    prev = torch.full((b * width, 1), BOS, dtype=torch.long, device=device)
    outputs = prev.view(b, width, 1)
    scores = torch.full((b, width), -torch.inf, device=device)
    scores[:, 0] = 0
    done = torch.zeros(b, width, dtype=torch.bool, device=device)
    state = None
    for _ in range(limit):
        logits, h = program.write_tokens(mem, prev, state)
        logp = logits[:, 0].log_softmax(-1).reshape(b, width, -1)
        # Finished paths are carried forward unchanged. No syntax/arity oracle in the search.
        logp.masked_fill_(done[:, :, None], -torch.inf)
        logp[:, :, PAD].masked_fill_(done, 0)
        scores, flat = (scores[:, :, None] + logp).flatten(1).topk(width, -1)
        back = flat // logp.size(-1)
        token = flat % logp.size(-1)
        idx = (back + width * torch.arange(b, device=device)[:, None]).flatten()
        state = tuple(s.index_select(1, idx) for s in h)
        outputs = torch.cat(
            (outputs.gather(1, back[:, :, None].expand(-1, -1, outputs.size(-1))), token[:, :, None]), 2
        )
        prev = token.reshape(-1, 1)
        done = done.gather(1, back) | token.eq(EOS)
        if done.all():
            break
    return outputs, scores, plan


@torch.inference_mode()
def reviewed(program, critic, questions, width=12, limit=384):
    outputs, scores, plan = beam(program, questions, width=width, limit=limit)
    flat = outputs.flatten(0, 1)
    valid, _, args = critic(flat)
    n = flat.ne(PAD).sum(1).float().clamp_min(1)
    agree = (plan[:, :8].softmax(-1).repeat_interleave(width, 0) * args.softmax(-1)).sum(-1)
    # One ranking for every task. No rejected program is executed.
    total = (
        scores.flatten() / n.pow(0.48)
        + 0.48 * F.logsigmoid(valid)
        + 0.38 * agree.clamp_min(0.00001).log()
    )
    pick = total.view(len(questions), width).argmax(1)
    selected = outputs[torch.arange(len(questions), device=pick.device), pick]
    answers = []
    for row in selected.tolist():
        end = EOS in row
        program_ids = row[1 : row.index(EOS) if end else len(row)]
        answers.append(("".join(program.words[j] for j in program_ids), end))
    return answers
