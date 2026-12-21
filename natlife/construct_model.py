"""Question conditioned code graph alignment and masked lexical reconstruction."""

import torch
from torch import nn
from torch.nn import functional as F

from .construct_structure import BUCKETS, CHAR_BUCKETS, EDIT_CLASSES, RADIUS, graph_weights


def bags(rows):
    sizes = torch.tensor([len(x) for x in rows])
    return torch.tensor([v for row in rows for v in row], dtype=torch.long), sizes.cumsum(0) - sizes


def graphs(rows):
    index, offsets = bags(rows)
    values = torch.tensor([w for row in rows for w in graph_weights(row)])
    return index, offsets, values


class Construction(nn.Module):
    """Compare code graphs with instructions and predict masked slots at candidate sites."""

    def __init__(self, vocab, hidden, d=96):
        super().__init__()
        self.grams = nn.EmbeddingBag(CHAR_BUCKETS, d, mode="sum")
        self.graph = nn.EmbeddingBag(BUCKETS, d, mode="sum")
        self.reader = nn.Sequential(nn.LayerNorm(4 * hidden), nn.Linear(4 * hidden, d), nn.SiLU())
        self.merge = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d), nn.LayerNorm(d))
        self.encoder = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))
        self.arity = nn.Linear(d, 8)
        self.words = nn.Embedding(vocab, 24, padding_idx=0)
        self.roles = nn.Embedding(len(EDIT_CLASSES) + 1, 16)
        self.local = nn.Sequential(
            nn.Linear(RADIUS * 2 * 24 + 16, 2 * d), nn.SiLU(), nn.Linear(2 * d, d), nn.LayerNorm(d)
        )
        self.combine = nn.Sequential(
            nn.Linear(3 * d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d), nn.LayerNorm(d)
        )
        self.restore = nn.Linear(d, vocab)
        self.scale = nn.Parameter(torch.tensor(2.4))
        nn.init.normal_(self.grams.weight, std=0.15)
        nn.init.normal_(self.graph.weight, std=0.12)

    def question(self, summary, grams):
        q = self.reader(F.dropout(summary, 0.14, self.training))
        spells = self.grams(*grams)
        spells = F.layer_norm(spells, (spells.size(-1),))
        return self.merge(torch.cat((q, F.dropout(spells, 0.15, self.training)), -1))

    def alignment(self, query, code):
        graph = self.graph(*code[:2], per_sample_weights=code[2])
        shape = self.encoder(F.dropout(graph, 0.06, self.training))
        return (F.normalize(query) @ F.normalize(shape).T) * self.scale.exp().clamp_max(50)

    def predict(self, query, patches):
        words, role = patches[..., :-1], patches[..., -1]
        if self.training:
            words = words.masked_fill(torch.rand_like(words, dtype=torch.float) < 0.085, 3)
        local = self.local(torch.cat((self.words(words).flatten(-2), self.roles(role)), -1))
        z = query[:, None, :].expand_as(local)
        state = self.combine(torch.cat((z, local, z * local), -1))
        return self.restore(state + local)

    def forward(self, summary, grams, code, patches):
        z = self.question(summary, grams)
        return self.alignment(z, code), self.predict(z, patches), self.arity(z)
