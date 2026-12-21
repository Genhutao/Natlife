"""N1 document memory. Per-sentence keys and token values receive a joint query.

The language trunk sees one block at a time. Cross-block attention is linear
in the number of stored blocks. No truncation, keyword list, or array of
possible answers is used when answering a question.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .neural_dialogue import restore
from .timeline import batch_text, decode, symbols

WIDTH = 128
MAX_BLOCKS = 2048
MAX_SYMBOLS = 32768
MAX_WORD = 12
D = 64


def blocks(text):
    """Lossless sentence splitting including dialogue quotes and multibyte symbols."""
    result = []
    block = []
    n = 0
    for c in text:
        size = sum(1 for _ in symbols(c))
        if n + size > WIDTH:
            result.append("".join(block))
            n = 0
            block = []
        block.append(c)
        n += size
        if c in "。？！；\n?!;" and n >= 2:
            result.append("".join(block))
            block = []
            n = 0
    if block:
        rest = "".join(block)
        if result and not rest.strip() and len(tuple(symbols(result[-1] + rest))) <= WIDTH:
            result[-1] += rest
        else:
            result.append(rest)
    if len(result) > MAX_BLOCKS:
        raise ValueError("too many blocks")
    return result


@dataclass(frozen=True)
class EvidenceRead:
    value: str
    answer_slot: int
    supports: tuple
    existence: float
    confidence: float
    relevant: float
    size: int

    def report(self):
        return dict(
            value=self.value,
            slot=self.answer_slot,
            support=list(self.supports),
            blocks=self.size,
            existence=round(self.existence, 5),
            confidence=round(self.confidence, 5),
            relevant=round(self.relevant, 5),
        )


@dataclass(frozen=True)
class Memory:
    ids: torch.Tensor
    kv: torch.Tensor
    hidden: torch.Tensor

    def without(self, index):
        keep = torch.arange(len(self.ids)) != index
        return Memory(self.ids[keep], self.kv[keep], self.hidden[keep])

    @property
    def nbytes(self):
        return sum(x.numel() * x.element_size() for x in (self.ids, self.kv, self.hidden))


class BlockReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(22024, D, padding_idx=0)
        self.norm = nn.LayerNorm(D)
        self.local = nn.Sequential(
            nn.Conv1d(D, 80, 5, padding=2), nn.SiLU(), nn.Conv1d(80, D, 5, padding=2), nn.SiLU()
        )
        self.key = nn.Linear(D, 4)
        self.reduce = nn.Sequential(nn.Linear(4 * D, 128), nn.SiLU(), nn.Linear(128, D), nn.LayerNorm(D))
        self.interact = nn.Sequential(
            nn.Linear(3 * D + 2, 128), nn.SiLU(), nn.Linear(128, D), nn.LayerNorm(D)
        )
        self.read = nn.Linear(D, 5)
        self.reason = nn.Sequential(nn.Linear(6 * D, 144), nn.SiLU(), nn.Linear(144, D), nn.LayerNorm(D))
        self.accept = nn.Linear(D, 2)
        self.attend = nn.Sequential(nn.Linear(3 * D, 80), nn.SiLU(), nn.Linear(80, 2))
        self.token = nn.Linear(D, 96)
        self.condition = nn.Linear(3 * D, 96)
        self.span = nn.Linear(96, 2)

    @classmethod
    def warm(cls):
        net = cls()
        base = restore("n1_sprout_clues")
        with torch.no_grad():
            net.embedding.weight.copy_(base["model"]["tok_emb.weight"])
        return net

    @classmethod
    def load(cls, name="n1_paragraph"):
        state = restore(name)
        if state["width"] != WIDTH:
            raise ValueError("block width mismatch")
        model = cls()
        model.load_state_dict(state["model"])
        return model.eval()

    def encode(self, ids):
        live = (ids > 0).unsqueeze(-1)
        x = self.norm(self.embedding(ids)) * live
        hidden = self.local(x.transpose(1, 2)).transpose(1, 2)
        weight = self.key(hidden).masked_fill(~live, -1e4).transpose(1, 2).softmax(-1)
        return self.reduce((weight @ hidden).flatten(1)), hidden

    def locate(self, kv, q, mask):
        addr = mask.float().cumsum(1) / mask.float().sum(1, keepdim=True).clamp_min(1)
        times = torch.stack((addr, 1 - addr), -1)
        qs = q[:, None].expand_as(kv)
        mixed = self.interact(torch.cat((kv, qs, kv * qs, times), -1))
        reads = self.read(mixed).transpose(1, 2).masked_fill(~mask[:, None, :], -1e4).softmax(2)
        context = self.reason(torch.cat((q, (reads @ mixed).flatten(1)), -1))
        joint = torch.cat((mixed, context[:, None].expand_as(kv), qs), -1)
        output = self.attend(joint).masked_fill(~mask[:, :, None], -1e4)
        return self.accept(context), output, joint

    def extract(self, ids, hidden, joint):
        spans = self.span(F.silu(self.token(hidden) + self.condition(joint).unsqueeze(-2)))
        return spans.masked_fill((ids < 8).unsqueeze(-1), -1e4)

    def compare(self, ids, kv, hidden, q, mask):
        decision, output, joint = self.locate(kv, q, mask)
        return decision, output, self.extract(ids, hidden, joint)

    def forward(self, ids, questions):
        b, n, w = ids.shape
        kv, hidden = self.encode(ids.flatten(0, 1))
        q, _ = self.encode(questions)
        return self.compare(ids, kv.reshape(b, n, D), hidden.reshape(b, n, w, D), q, ids[:, :, 0] > 0)

    @torch.inference_mode()
    def remember(self, lines):
        if not lines or len(lines) > MAX_BLOCKS:
            raise ValueError("invalid document")
        ids, _ = batch_text(lines)
        if ids.shape[1] > WIDTH + 2:
            raise ValueError("oversized block")
        stored = []
        for part in ids.split(64):
            key, value = self.encode(part)
            stored.append((key, value.half()))
        return Memory(ids.int(), torch.cat([x for x, _ in stored]), torch.cat([x for _, x in stored]))

    @torch.inference_mode()
    def recall(self, mem, question):
        ids = mem.ids
        if not len(ids):
            return EvidenceRead("", 0, (), 0.0, 0.0, 0.0, 0)
        qids, _ = batch_text([question])
        if qids.shape[1] > WIDTH + 2:
            raise ValueError("oversized question")
        q, _ = self.encode(qids)
        logits, weights, codes = self.locate(mem.kv[None], q, ids[None, :, 0] > 0)
        existence, relevance = logits.sigmoid()[0].tolist()
        p, j = weights[0, :, 0].softmax(0).max(0)
        j = int(j)
        spans = self.extract(ids[j], mem.hidden[j].float(), codes[0, j])
        start, end = spans.softmax(0).unbind(-1)
        joint = start[:, None] * end[None, :]
        value, at = torch.triu(torch.tril(joint, MAX_WORD - 1)).flatten().max(0)
        a, b = divmod(int(at), len(start))
        certainty = float((p * value).clamp_min(0).sqrt())
        try:
            v = decode(ids[j, a : b + 1].tolist())
        except (ValueError, UnicodeError):
            v = ""
        supports = tuple(i + 1 for i, k in enumerate(weights[0, :, 1].sigmoid().tolist()) if k >= 0.6)
        if existence < 0.75 or relevance < 0.7 or certainty < 0.60 or j + 1 not in supports:
            v = ""
        return EvidenceRead(v, j + 1 if v else 0, supports, existence, certainty, relevance, len(ids))
