"""Character decoder with a learned copy distribution over the current neural evidence."""

import torch
from torch import nn
from torch.nn import functional as F

from .dialogue_state import MAX_NAME, MOODS, ROLES, STYLES
from .timeline import decode

BOS = 1
EOS = 2
VARIANTS = 4


class DialogueVoice(nn.Module):
    def __init__(self, alphabet, width=144, events=0, *, styles=STYLES):
        super().__init__()
        self.register_buffer("alphabet", torch.as_tensor(alphabet, dtype=torch.long))
        self.width = width
        self.features = nn.Sequential(
            nn.Linear(len(styles) + len(ROLES) + len(MOODS) + VARIANTS + MAX_NAME, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.LayerNorm(width),
        )
        self.embedding = nn.Embedding(len(alphabet) + MAX_NAME, 72, padding_idx=0)
        self.speech = nn.GRU(width + 72, width, batch_first=True)
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, len(alphabet) + MAX_NAME))

        self.events = events
        if events:
            self.attend = nn.Linear(len(styles), 1)
            self.occasion = nn.Linear(events - 1, width, bias=False)
            self.tone = nn.Linear(VARIANTS, width, bias=False)
            self.layer = nn.LayerNorm(width)
            nn.init.normal_(self.occasion.weight, std=0.25)

    def condition(self, style, role, mood, variant, present, event=None):
        ctx = self.features(torch.cat((style, role, mood, variant, present), -1))
        if event is None or not self.events:
            return ctx
        weight = self.attend(style).sigmoid()
        evidence = event[:, 1:].square()
        # Confidence matters. Diffuse evidence should leave the neutral response unchanged.
        color = self.occasion(evidence) * 6 + self.tone(variant) * evidence.sum(-1, keepdim=True)
        return self.layer(ctx + weight * color)

    def forward(self, ctx, previous, state=None):
        x = torch.cat((ctx[:, None, :].expand(-1, previous.shape[1], -1), self.embedding(previous)), 2)
        g = self.speech
        if state is None:
            state = ctx[None]
        if x.device.type == "privateuseone":
            h = state[0]
            rows = []
            for item in x.unbind(1):
                ir, iz, inn = F.linear(item, g.weight_ih_l0, g.bias_ih_l0).chunk(3, -1)
                hr, hz, hn = F.linear(h, g.weight_hh_l0, g.bias_hh_l0).chunk(3, -1)
                new = (inn + (ir + hr).sigmoid() * hn).tanh()
                h = new + (iz + hz).sigmoid() * (h - new)
                rows.append(h)
            hidden, state = torch.stack(rows, 1), h[None]
        else:
            hidden, state = g(x, state)
        return self.readout(hidden), state

    @torch.no_grad()
    def generate(self, style, role, mood, variant, entity, limit=54, *, event=None):
        symbols = torch.cat((self.alphabet[None].expand(len(entity), -1), entity), 1)
        prev = torch.full((len(entity), 1), BOS, dtype=torch.long, device=style.device)
        ctx = self.condition(style, role, mood, variant, (entity != 0).float(), event)
        state = None
        rows = []
        ended = torch.zeros_like(prev, dtype=torch.bool)
        for _ in range(limit):
            logits, state = self(ctx, prev, state)
            prev = logits[:, 0].masked_fill(symbols == 0, -10000).argmax(-1, keepdim=True)
            ended = ended | (prev == EOS)
            rows.append(symbols.gather(1, prev).masked_fill(ended, EOS))
            if ended.all():
                break
        output = []
        for row in torch.cat(rows, 1).tolist():
            try:
                result = decode(row[: row.index(EOS)] if EOS in row else row)
                output.append((result, EOS in row))
            except ValueError:
                output.append(("", False))
        return output
