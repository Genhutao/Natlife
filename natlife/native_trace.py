"""Learn a cue and a distributed update inside Adhara2's final fast MLP.

Only the current utterance is encoded. Nothing from an encounter survives
write() except changes to the model's native W1 and W2 buffers. The shared
writer uses the base embedding geometry. Generated tokens are chosen by the
unaltered vocabulary head, without a shortlist or a token bias.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

DIM = 512
STEPS = 12
WIDTH = 128
CAP = 96
EOS = 2
SLOTS = 2
ROLES = ("none", "read", "write")
FIELDS = ("none", "where", "emotion", "parcel", "heard", "meal", "preference",
          "scene", "intention", "choice")
SEED = 482153
WRITE_SCALE = 0.030
FRAME_SCALE = 0.048
MARKER = 0.38


@dataclass
class Input:
    # The rows are local to one call. Position zero means no argument.
    parts: torch.Tensor
    context: torch.Tensor
    flat: torch.Tensor
    owners: torch.Tensor
    starts: torch.Tensor

    def select(self, rows):
        return Input(*(getattr(self, k)[rows] for k in self.__annotations__))


def batch(tok, texts):
    """Encode Unicode positions, retaining all byte fallbacks for this call."""
    if not texts or any(not t or len(t) >= CAP for t in texts):
        raise ValueError(f"expected 1..{CAP-1} characters per utterance")
    width = 1 + max(map(len, texts))
    char_parts, context, ids, owners, starts = [], [], [], [], []
    for text in texts:
        chunks = [tok.encode(c, allow_special=False) for c in text]
        if any(not 1 <= len(p) <= 4 for p in chunks):
            raise ValueError("non-byte tokenizer")
        pad = width - len(text) - 1
        char_parts.append([[0] * 4] + [p + [0] * (4 - len(p)) for p in chunks] + [[0] * 4] * pad)
        # A merged BPE token supplies local context even for a position that
        # would be split at a different boundary on its own.
        words = tok.encode(text, allow_special=False)
        aligned = [w for w in words for _ in tok._id_to_bytes[w]]
        ctx, flat, src, offsets = [0], [0], [0], [0]
        j = 0
        for i, (c, p) in enumerate(zip(text, chunks, strict=True), 1):
            ctx.append(aligned[j])
            j += len(c.encode())
            offsets.append(len(flat))
            flat.extend(p)
            src.extend([i] * len(p))
        if j != len(aligned):
            raise ValueError("incomplete BPE alignment")
        context.append(ctx + [0] * pad)
        ids.append(flat)
        owners.append(src)
        starts.append(offsets + [0] * pad)
    size = max(map(len, ids)) + STEPS
    for p, s in zip(ids, owners, strict=True):
        p.extend([0] * (size - len(p)))
        s.extend([0] * (size - len(s)))
    # The release tokenizer memoizes chunks. They must not serve as state.
    tok._chunk_cache.clear()
    return Input(*(torch.tensor(x, dtype=torch.long) for x in (char_parts, context, ids, owners, starts)))


def _leading(matrix):
    """Deterministic power iteration on the actual frozen prior."""
    v = torch.ones(matrix.shape[1])
    for _ in range(12):
        v = F.normalize(matrix.T @ (matrix @ v), dim=0)
    u = F.normalize(matrix @ v, dim=0)
    return u, v


def spectrum(w):
    w = w.float()
    u, v = _leading(w)
    sigma = u @ w @ v
    return dict(first=float(sigma), energy=float(sigma.square() / w.square().sum()),
                residual=float((w - sigma * u[:, None] * v).norm()))


@dataclass
class Predictions:
    role: torch.Tensor
    field: torch.Tensor
    spans: torch.Tensor
    cue: torch.Tensor


class Mixer(nn.Module):
    def __init__(self, distance):
        super().__init__()
        self.distance = distance
        self.norm = nn.LayerNorm(WIDTH)
        self.mix = nn.Linear(WIDTH * 3, WIDTH * 2)
        self.out = nn.Linear(WIDTH, WIDTH)

    def forward(self, x, mask):
        d = self.distance
        y = F.pad(self.norm(x) * mask, (0, 0, d, d))
        neighbors = torch.cat([y[:, :-2*d], y[:, d:-d], y[:, 2*d:]], -1)
        return (x + self.out(F.glu(self.mix(neighbors), -1))) * mask


class Trace(nn.Module):
    """A shared slow adapter, with no per-session tensors of its own."""

    def __init__(self, embedding, prior):
        super().__init__()
        if embedding.shape[1] != 1024 or prior.shape != (DIM, 1024):
            raise ValueError("expected the Adhara2 1024/512/1024 memory layout")
        gen = torch.Generator().manual_seed(SEED)

        def frozen(name, tensor):
            self.register_buffer(name, tensor.detach(), persistent=False)

        # Tied with the actual LM head. No learned answer table.
        lift = torch.linalg.qr(torch.randn(1024, DIM, generator=gen)).Q
        frozen("lift", lift)
        vectors = F.normalize(embedding.detach().float() @ lift)
        vectors[0].zero_()
        frozen("vectors", vectors)
        frozen("features", F.normalize(vectors[:, :WIDTH]) * WIDTH**0.5)
        raw = prior.detach().float().clone()
        u, v = _leading(raw)
        frozen("left", u)
        frozen("prior", raw)
        # The dominant native prior survives. Use its near-null directions
        # as a shared, initially isotropic, learnable read/write frame.
        frame = torch.randn(1024, DIM, generator=gen)
        frame = torch.linalg.qr(frame - v[:, None] * (v @ frame)).Q.T
        frame = frame - u[:, None] * (u @ frame)
        frozen("frame", frame.contiguous())
        phase = torch.randint(2, (STEPS, DIM), generator=gen) * 2 - 1
        frozen("phase", phase.float())
        # Orthogonal reference channels measure a coherent binding separately
        # from accidental content norm under interference. They carry no IDs.
        frozen("markers", torch.linalg.qr(torch.randn(DIM, STEPS, generator=gen)).Q.T.contiguous())
        self.frame_gain = nn.Parameter(torch.zeros(1024))
        self.relations = nn.Parameter(torch.randn(len(FIELDS), DIM))
        self.cue_gain = nn.Parameter(torch.zeros(DIM))
        self.empty = nn.Parameter(torch.randn(2, DIM))
        self.input = nn.Linear(2 * WIDTH, WIDTH)
        self.null = nn.Parameter(torch.randn(WIDTH))
        self.mixers = nn.ModuleList(Mixer(d) for d in (1, 1, 2, 3, 5))
        self.norm = nn.LayerNorm(WIDTH)
        self.pool = nn.Linear(WIDTH, 4)
        self.reduce = nn.Sequential(nn.Linear(4 * WIDTH, WIDTH), nn.SiLU(), nn.LayerNorm(WIDTH))
        self.role = nn.Linear(WIDTH, len(ROLES))
        self.field = nn.Linear(WIDTH, SLOTS * len(FIELDS))
        self.pointer = nn.Linear(WIDTH, WIDTH)
        self.intent = nn.Linear(WIDTH, WIDTH)
        self.endpoints = nn.Linear(WIDTH, SLOTS * 6)

    def w1(self):
        return self.prior + FRAME_SCALE * self.frame * (1 + 0.5 * self.frame_gain.tanh())

    def forward(self, item):
        parts, context = item.parts, item.context
        valid = context.ne(0)
        valid[:, 0] = True
        mask = valid.unsqueeze(-1)
        char = self.features[parts].sum(2) / parts.ne(0).sum(-1, keepdim=True).clamp_min(1).sqrt()
        x = self.input(torch.cat([char, self.features[context]], -1))
        x[:, 0] = self.null
        x = F.dropout(x, 0.09, self.training) * mask
        for block in self.mixers:
            x = block(x, mask)
        x = self.norm(x)
        pooled = self.pool(x).masked_fill(~mask, -1e4).transpose(1, 2).softmax(-1) @ x
        ctx = self.reduce(pooled.flatten(1))
        role = self.role(ctx)
        field = self.field(ctx).view(-1, SLOTS, len(FIELDS))
        raw = self.endpoints(F.silu(self.pointer(x) + self.intent(ctx)[:, None]))
        spans = raw.masked_fill(~mask, -1e4).transpose(1, 2).reshape(len(x), SLOTS, 3, 2, -1)
        cue = self.bind(item, field, spans)
        return Predictions(role, field, spans, cue)

    def bind(self, item, field, spans):
        # Expected boundary membership. Even a partly uncertain subject can
        # contribute. Beginning/end emphasis distinguishes reversed names.
        p, q = (spans[:, :, :2] * 1.25).softmax(-1).unbind(3)
        membership = p.cumsum(-1) * q.flip(-1).cumsum(-1).flip(-1)
        weights = membership + p * 0.45 + q * 0.15
        char = F.normalize(self.vectors[item.parts].sum(2), dim=-1)
        args = weights.flatten(1, 2) @ char
        args = args.view(len(char), SLOTS, 2, DIM) + weights[..., :1] * self.empty / DIM**0.5
        args = F.normalize(args, dim=-1) * DIM**0.5
        relation = (field * 1.3).softmax(-1) @ self.relations
        mixed = (args[:, :, 0] * args[:, :, 1] * relation).tanh()
        return F.normalize((mixed + 0.16 * relation) * (1 + 0.4 * self.cue_gain.tanh()), dim=-1)

    def values(self, item, spans, steps):
        """Differentiable mixture of tied subword embeddings, including EOS.

        steps is [B, P]. There is no decoded span, argmax token or text
        serializer between the writer and the fast-weight update.
        """
        begin, end = (spans[:, :, 2] * 1.35).softmax(-1).unbind(2)
        tail = end.flip(-1).cumsum(-1).flip(-1)
        offsets = item.starts[:, None, :] + steps[:, :, None]
        rows = torch.arange(len(begin))[:, None, None]
        source = item.owners[rows, offsets]
        prev = item.owners[rows, (offsets - 1).clamp_min(0)]

        def survive(positions):
            flat = positions.flatten(1)
            wt = tail.gather(2, flat[:, None].expand(-1, SLOTS, -1))
            return wt.view(len(begin), SLOTS, *positions.shape[1:]) * positions[:, None].ne(0)

        alive = survive(source)
        stop = (survive(prev) - alive).clamp_min(0) * steps[:, None, :, None].gt(0)
        v = self.vectors[item.flat[rows, offsets]]
        start = begin[:, :, None] * item.starts[:, None, None].ne(0)
        content = torch.einsum("bspt,bptd->bspd", start * alive, v)
        return content + (start * stop).sum(-1, keepdim=True) * self.vectors[EOS]

    def address(self, cue, steps):
        x = cue[:, :, None] * self.phase[steps][:, None]
        return F.normalize(x - (x @ self.left).unsqueeze(-1) * self.left, dim=-1)

    def content(self, vectors):
        return vectors - (vectors @ self.markers.T) @ self.markers

    def pack(self, vectors, steps):
        return self.content(vectors) + MARKER * self.markers[steps][:, None]

    def hidden(self, address, w1):
        return F.silu(address @ w1)

    @staticmethod
    def hidden_norm(hidden):
        return hidden.norm(dim=-1, keepdim=True).clamp_min(FRAME_SCALE * 0.32)

    def phi(self, cue, steps, w1):
        x = self.hidden(self.address(cue, steps), w1)
        return x / self.hidden_norm(x)
