"""A read can check content with no second copy of the episode."""

import pytest
import torch

from natlife.native_coupled import WIDTH, coherence, lift, observed, predict
from natlife.native_plastic import BASIS, GROUP


def fixture():
    g = torch.Generator().manual_seed(601)
    h = torch.linalg.qr(torch.randn(64, 12, generator=g), mode="reduced").Q.T
    v = torch.randn(7, GROUP, 64, generator=g)
    return h, v


def test_null_space_does_not_claim_to_authenticate_content():
    h, v = fixture()
    invisible = v + 0.8 * h[10]
    torch.testing.assert_close(observed(v, h), observed(invisible, h), atol=1e-6, rtol=1e-5)


def test_binding_is_orthogonal_to_lifetime_and_query():
    h, v = fixture()
    model = observed(v, h)
    assert model.shape == (7, WIDTH)
    ex = lift(model, h)
    torch.testing.assert_close(predict(ex, h), model, rtol=2e-5, atol=3e-6)
    key = BASIS[0] @ ex
    marks = (BASIS[1:] @ ex) @ h[0]
    assert key.abs().max() < 1e-6 and marks.abs().max() < 1e-6
    original = BASIS[0][None, :, None] * v[:, :1, :] + torch.arange(4.0)[None, :, None] * h[0]
    torch.testing.assert_close(predict(ex + original, h), model, rtol=2e-5, atol=3e-6)


@pytest.mark.parametrize("gain", [0.0, 0.35, 1.0, 2.0])
def test_direction_and_scale_agreement(gain):
    h, v = fixture()
    x = observed(v, h)
    y = observed(v * gain, h)
    tau = 2 * gain / (1 + gain**2)
    torch.testing.assert_close(coherence(x, y), torch.full((len(v),), tau))
    torch.testing.assert_close(coherence(y, x), coherence(x, y))
    assert coherence(x, x.roll(1, 0)).max() < 0.997
    missing = torch.zeros_like(x)
    assert not coherence(missing, missing).any()
