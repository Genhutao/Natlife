"""A learned lexical residual for the N1 relation reader.

Six overlapping windows cover each position. The tokenizer only supplies
numeric vocabulary indices. The model decides how a local association bears
on identity, assertion, time and read depth. No text retrieval at inference.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .native_binding import FIELDS, ROLES, SLOTS, SPANS
from .neural_dialogue import restore
from .path_binder import STEPS, PathBinder

ALIGNED = "n1_cue_affinity"
PERMUTED = "n1_cue_permuted"


def lookup(keys, ids):
    if ids.ndim != 2 or ids.shape[1] < 3:
        raise ValueError("invalid symbol batch")
    center = ids.long()
    padded = F.pad(center, (2, 2))
    prev = padded[:, 1:-3]
    left = padded[:, :-4]
    nxt = padded[:, 3:-1]
    right = padded[:, 4:]
    codes = torch.stack(
        [
            center,
            prev * 32768 + center,
            center * 32768 + nxt,
            (left * 32768 + prev) * 32768 + center,
            (prev * 32768 + center) * 32768 + nxt,
            (center * 32768 + nxt) * 32768 + right,
        ],
        dim=-1,
    )
    # Padding to the left cannot silently turn a trigram into a unigram.
    legal = torch.stack([center, prev, center, left, prev, center], dim=-1).ge(8)
    pos = torch.searchsorted(keys, codes).clamp(max=keys.numel() - 1)
    return (pos + 1).masked_fill(~legal | keys[pos].ne(codes), 0)


class LexicalReader(PathBinder):
    def __init__(self, keys, table):
        super().__init__()
        if not (
            keys.ndim == 1
            and len(keys) >= 1
            and table.ndim == 2
            and len(table) == len(keys) + 1
            and not table[0].any()
        ):
            raise ValueError("invalid feature vocabulary")
        self.register_buffer("lexicon", keys)
        self.register_buffer("features", table)
        self.lexical = nn.Linear(6 * table.shape[1], self.tok.embedding_dim, bias=False)
        nn.init.zeros_(self.lexical.weight)
        self.drop = nn.Dropout(0.12)

    @classmethod
    def load(cls, name=ALIGNED):
        data = restore(name)
        if data["layout"] != (ROLES, FIELDS, SLOTS, SPANS, STEPS, 6):
            raise ValueError("wrong layout")
        state = data["model"]
        self = cls(state["lexicon"], state["features"])
        self.load_state_dict(state)
        return self.eval()

    def forward(self, ids, indices=None):
        if indices is None:
            indices = lookup(self.lexicon, ids)
        mask = ids.gt(0).unsqueeze(-1)
        neighborhood = F.embedding(indices, self.features).flatten(2)
        x = self.norm(self.tok(ids) + self.lexical(self.drop(neighborhood))) * mask
        for layer in self.stages:
            x = layer(x, mask)
        att = self.att(x).masked_fill(~mask, -1e4).transpose(1, 2).softmax(-1)
        context = self.reduce((att @ x).flatten(1))
        raw = self.out(F.silu(self.local(x) + self.attend(context)[:, None]))
        spans = raw.masked_fill(~mask, -1e4).transpose(1, 2)
        fields = self.fields(context).view(len(ids), SLOTS, len(FIELDS))
        state = self.initial(context).tanh()
        current = fields[:, 0]
        sequence = []
        for _ in range(STEPS):
            state = self.transition(self.input(current.softmax(-1)), state)
            current = self.choose(state)
            sequence.append(current)
        return self.roles(context), fields, spans, torch.stack(sequence, 1)
