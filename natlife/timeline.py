"""A character-copy N1 encoder for day-addressed fast weights and conversational recall."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .model import NatlifeConfig, NatlifeModel

DAYS = 32
UNSPECIFIED = DAYS
OUTSIDE = DAYS + 1
FIELDS = 8
WIDTH = 8
PEER = 4
BITS = 20
CONFIG = NatlifeConfig(
    d_model=64,
    n_heads=4,
    n_kv_heads=2,
    n_layers=2,
    initial_experts=4,
    top_k=2,
    max_seq_len=96,
    local_window_size=48,
    expert_hidden=96,
    shared_hidden=64,
)


# Reversible symbol stream. Frequent code points occupy one position. Other UTF-8
# sequences use byte fallback. No domain terms or word splitting rules.
def symbols(text):
    for char in text:
        n = ord(char)
        if n < 256:
            yield n + 8
        elif 0x4E00 <= n <= 0x9FFF:
            yield n - 0x4E00 + 264
        elif 0x3000 <= n < 0x3100:
            yield n - 0x3000 + 21256
        elif 0xFF00 <= n < 0x10000:
            yield n - 0xFF00 + 21512
        else:
            for b in char.encode("utf8"):
                yield 21768 + b


def decode(ids):
    buf = bytearray()
    for x in ids:
        if 8 <= x < 264:
            n = x - 8
        elif 264 <= x < 21256:
            n = x - 264 + 0x4E00
        elif 21256 <= x < 21512:
            n = x - 21256 + 0x3000
        elif 21512 <= x < 21768:
            n = x - 21512 + 0xFF00
        elif 21768 <= x < 22024:
            buf.append(x - 21768)
            continue
        else:
            raise ValueError("unassigned symbol")
        buf.extend(chr(n).encode("utf8"))
    return buf.decode("utf8")


def batch_text(texts, device="cpu"):
    rows = [[1, *symbols(t), 2] for t in texts]
    if not rows or min(map(len, rows)) < 3:
        raise ValueError("non-empty event required")
    width = max(map(len, rows))
    return torch.tensor([r + [0] * (width - len(r)) for r in rows], device=device), torch.tensor(
        [len(r) for r in rows], device=device
    )


@dataclass
class Observation:
    slot: torch.Tensor
    age: torch.Tensor
    flags: torch.Tensor
    spans: torch.Tensor
    value: torch.Tensor
    peer: torch.Tensor

    def row(self, i):
        return Observation(*(getattr(self, k)[i] for k in vars(self)))


def segment_indices(scores, limit):
    """MAP interval under independent tag logits, including an empty interval."""
    b, t = scores.shape
    offsets = torch.arange(limit, device=scores.device)
    starts = torch.arange(t, device=scores.device)[:, None]
    windows = F.pad(scores, (0, limit), value=-10000)[:, starts + offsets]
    totals = windows.cumsum(-1).reshape(b, -1)
    value, where = totals.max(-1, keepdim=True)
    start = where // limit
    end = where % limit
    return (start + offsets).masked_fill((value <= 0) | (offsets > end), t)


class TimelineN1(NatlifeModel):
    """The same sparse N1 blocks read both directions of one utterance for span supervision."""

    def __init__(self, config=CONFIG):
        super().__init__(config)
        d = config.d_model
        self.tag = nn.Sequential(nn.Linear(d * 2, d), nn.SiLU(), nn.Linear(d, 2))
        self.pooling = nn.Linear(2 * d, 3)
        self.address = nn.Linear(2 * d, FIELDS)
        self.time_head = nn.Sequential(nn.Linear(2 * d, 128), nn.SiLU(), nn.Linear(128, DAYS + 2))
        self.quality = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, 4))
        self.tok_emb.requires_grad_(False)
        self.state_adapter.requires_grad_(False)

    def encode_context(self, ids, lengths):
        b, t = ids.shape
        positions = torch.arange(t, device=ids.device)[None]
        rev = (lengths[:, None] - 1 - positions).clamp_min(0)
        mask = positions >= lengths[:, None]
        all_ids = torch.cat((ids, ids.gather(1, rev).masked_fill(mask, 0)))
        info = super().forward(all_ids, project_logits=False)
        first, last = info["hidden"].chunk(2)
        x = torch.cat([first, last.gather(1, rev[:, :, None].expand_as(last))], -1)
        return x, mask, info["aux_loss"]

    def forward(self, ids, lengths):
        x, mask, aux = self.encode_context(ids, lengths)
        t = ids.size(1)
        att = self.pooling(x).masked_fill(mask[:, :, None], -100).transpose(1, 2).softmax(-1)
        field, day, role = (att @ x).unbind(1)
        spans = self.tag(x).masked_fill((ids < 8)[:, :, None], -100)

        def copy(scores, n):
            index = segment_indices(scores, n)
            part = F.pad(ids, (0, 1)).gather(1, index)
            return F.normalize(self.tok_emb(part), dim=-1) * (index != t)[:, :, None].to(x.dtype)

        return Observation(
            self.address(field),
            self.time_head(day),
            self.quality(role),
            spans,
            copy(spans[:, :, 0], WIDTH),
            copy(spans[:, :, 1], PEER),
        ), aux
