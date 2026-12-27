"""An Adhara evaluation can precede training with the same rotation width."""

import torch

from natlife.model import NatlifeConfig, NatlifeModel


def test_inference_first_cache_is_safe_for_a_fresh_training_backward():
    from neural.model import _ROPE_SIGN_CACHE, _get_rope_sign

    device = torch.device("cpu")
    key = (str(device), 8, torch.float32)
    old = _ROPE_SIGN_CACHE.pop(key, None)
    try:
        with torch.inference_mode():
            prior = _get_rope_sign(8, device, torch.float32)
            assert prior.is_inference()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(497)
            m = NatlifeModel(
                NatlifeConfig(vocab_size=264, d_model=32, n_heads=4, n_kv_heads=2, n_layers=1)
            )
            ids = torch.tensor([[1, 27, 61, 25]])
            with torch.inference_mode():
                before = m(ids)["logits"].clone()
            out = m(ids)["logits"]
            torch.testing.assert_close(out, before)
            out.square().mean().backward()
            grad = m.blocks[0].attn.qkv_proj.weight.grad
            assert torch.isfinite(grad).all() and grad.abs().max() > 0
        assert not _ROPE_SIGN_CACHE[key].is_inference()
        torch.testing.assert_close(_ROPE_SIGN_CACHE[key], prior)
    finally:
        _ROPE_SIGN_CACHE.pop(key, None)
        if old is not None:
            _ROPE_SIGN_CACHE[key] = old
