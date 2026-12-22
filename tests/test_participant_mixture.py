"""Sparse batch routing, confidence and unrelated utterance boundaries."""

from random import Random

import torch
from torch import nn

from natlife.participant_frame_footing import sample
from natlife.participant_mixture import Mixture, Router
from natlife.participant_net import WIDTH


class Fake(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.emb = nn.Embedding(32, WIDTH)
        self.scale = scale
        self.count = []

    def forward(self, x):
        self.count.append(x.shape[0])
        return (x * self.scale, x[:, 0] * self.scale)


class Pick(nn.Module):
    def forward(self, x, emb):
        return x[:, 0] % 2 - 0.5


def test_partition_is_sparse_and_stable():
    first, second = Fake(2), Fake(4)
    net = Mixture(first, second, Pick())
    x = torch.tensor([[1, 2], [2, 3], [9, 2], [7, 8], [2, 3]])
    got, head = net(x)
    expected = x * torch.tensor([[4], [2], [4], [4], [2]])
    assert got.equal(expected) and head.equal(expected[:, 0])
    assert first.count == [2] and second.count == [3]
    assert net(x[1:2])[0].equal(expected[1:2])
    assert net(x[2:4])[0].equal(expected[2:4])
    assert first.count == [2, 1] and second.count == [3, 2]


def test_pad_tokens_do_not_change_gate():
    torch.manual_seed(57)
    gate = Router().eval()
    table = nn.Embedding(16, WIDTH)
    x = torch.tensor([[1, 2, 3, 0], [3, 4, 0, 0]])
    longer = torch.nn.functional.pad(x, (0, 8))
    torch.testing.assert_close(gate(x, table(x)), gate(longer, table(longer)))


def test_cp_offsets_and_markers():
    rng = Random(588)
    for _ in range(1200):
        item = sample(rng)
        assert 0 < len(item.text) <= 94
        assert all(
            (lo == hi == 0) or 1 <= lo <= hi <= len(item.text)
            for lo, hi in zip(item.bounds[::2], item.bounds[1::2])
        )
        for j, code in enumerate(item.persons):
            a, b = item.bounds[2 * j : 2 * j + 2]
            assert bool(code) == bool(a)
            if code in (2, 3):
                assert item.text[a - 1 : b] == ("我" if code == 2 else "你")
