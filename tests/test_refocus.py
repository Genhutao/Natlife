import torch

from natlife.refocus import Refocus


def test_cannot_observe_shapes_of_unvisited_traces():
    g = torch.Generator().manual_seed(8651)
    net = Refocus().eval()
    cues = torch.tensor([[True, True, True, False]])
    prior = torch.rand(1, 4, generator=g)
    tried = torch.tensor([[False, True, False, False]])
    visible = torch.tensor([[True, False, False, True]])
    similarity = torch.randn(1, 4, 4, generator=g)
    available = torch.rand(1, 4, generator=g)
    ref = net(cues, prior, tried, similarity, available, visible)
    similarity[:, ~visible[0]] = torch.nan
    available[:, ~visible[0]] = torch.nan
    similarity[:, :, ~cues[0]] = torch.nan
    actual = net(cues, prior, tried, similarity, available, visible)
    for a, b in zip(ref, actual, strict=True):
        torch.testing.assert_close(a, b)
    assert actual[1][0, [1, 3]].max() < -1000
    assert actual[2][0, [1, 2]].max() < -1000
