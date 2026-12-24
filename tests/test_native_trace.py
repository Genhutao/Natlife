"""No downloaded weights or private profiles required."""

from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from natlife.native_trace import DIM, EOS, STEPS, Trace, batch
from natlife.native_trace_runtime import Runtime, fit_delta


class ByteTokenizer:
    _id_to_bytes = {i + 8: bytes([i]) for i in range(256)}

    def __init__(self):
        self._chunk_cache = {}

    def encode(self, text, *, allow_special):
        assert not allow_special
        self._chunk_cache[text] = True
        return [v + 8 for v in text.encode()]


@pytest.fixture(scope="module")
def net():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    with torch.random.fork_rng():
        torch.manual_seed(8081)
        prior = torch.randn(DIM, 1) @ torch.randn(1, 1024) / 60
        yield Trace(torch.randn(264, 1024), prior).eval()
    torch.set_num_threads(old)


def test_multibyte_soft_write_and_eos(net):
    tok = ByteTokenizer()
    data = batch(tok, ["新桥边。", "去桥边吗"])
    assert not tok._chunk_cache
    positions = torch.tensor([2, 3]).expand(2, 2, 3, 2)
    spans = 100.0 * F.one_hot(positions, data.context.shape[1])
    steps = torch.arange(STEPS)[None].expand(2, -1)
    v = net.values(data, spans, steps)
    goal = tok.encode("桥边", allow_special=False) + [EOS]
    torch.testing.assert_close(v[0, 0, : len(goal)], net.vectors[goal])
    assert not v[:, :, len(goal) :].count_nonzero()
    # Normalizing across slots instead of features would break this identity.
    z = net(data).cue
    q = net.address(z, steps)
    torch.testing.assert_close(q[:, :1], net.address(z[:, :1], steps))
    torch.testing.assert_close(q.norm(dim=-1), torch.ones_like(q[..., 0]))


def test_dense_and_factorized_kernel_agree(net):
    cue = torch.randn(2, 1, DIM)
    q = net.phi(cue, torch.tensor([[2], [4]]), net.w1())[:, 0, 0]
    v = torch.randn(2, DIM)
    dense = torch.einsum("bi,bj->bij", q, v)
    k = q.flip(0)
    actual = (k[:, None] @ dense).squeeze(1)
    expected = (k * q).sum(-1, keepdim=True) * v
    torch.testing.assert_close(actual, expected)
    # The write frame must preserve the dominant direction of the prior.
    assert (net.left @ (net.w1() - net.prior)).norm() < 1e-5


def test_overwrite_erases_the_suffix(net):
    keys = net.phi(torch.randn(1, 1, DIM), torch.arange(STEPS)[None], net.w1())[0, 0]
    v = torch.randn(STEPS, DIM)
    w = fit_delta(keys, v, torch.zeros(1024, DIM))
    new = torch.zeros_like(v)
    new[:2] = torch.randn(2, DIM)
    updated = fit_delta(keys, new, w)
    torch.testing.assert_close(keys @ updated, new, atol=0.001, rtol=0.001)


def test_restore_rejects_strings_and_nonfinite_updates():
    mem = SimpleNamespace(live_W1=torch.ones(5, 6), live_W2=torch.zeros(6, 5))
    fw = SimpleNamespace(model=SimpleNamespace(blocks=[SimpleNamespace(memory=mem)]))
    rt = Runtime(fw, None)
    good = rt.snapshot()
    with pytest.raises(ValueError):
        rt.restore(dict(good, transcript="past event"))
    bad = rt.snapshot()
    bad["live_W1"].zero_()
    bad["live_W2"][0, 0] = float("nan")
    with pytest.raises(ValueError):
        rt.restore(bad)
    torch.testing.assert_close(mem.live_W1, good["live_W1"])


def test_phase_distinguishes_order_and_context_invariance(net):
    from natlife.native_phase import PhaseTrace

    with torch.random.fork_rng():
        torch.manual_seed(44321)
        m = PhaseTrace(torch.randn(264, 1024), net.prior).eval()
    tok = ByteTokenizer()
    item = batch(tok, ["钥匙在家", "我去找钥匙", "匙钥在哪里", "钥链在家", "钥匙收了"])
    n = len(item.parts)
    idx = torch.zeros((n, 2, 3, 2), dtype=torch.long)
    idx[:, 0, 0] = torch.tensor([[1, 2], [4, 5], [1, 2], [1, 2], [1, 2]])
    spans = 100 * F.one_hot(idx, item.context.size(1)).float()
    fields = 100 * F.one_hot(torch.tensor([[1, 0]] * 4 + [[3, 0]]), len(m.relations)).float()
    keys = m.bind(item, fields, spans)
    steps = torch.arange(STEPS)[None].expand(n, -1)
    q = m.phi(keys, steps, m.w1())[:, 0]
    torch.testing.assert_close(q[0], q[1])
    for j in (2, 3, 4):
        assert float((q[0] * q[j]).sum(-1).mean().detach()) < 0.24
    v = m.pack(torch.zeros(n, 1, STEPS, DIM), steps)
    weights = fit_delta(q[0], v[0, 0], torch.zeros(q.shape[-1], DIM))
    read = q @ weights
    torch.testing.assert_close(read[1], v[1, 0], atol=0.0001, rtol=0.001)
    assert torch.all((read[2:] * m.markers).sum(-1).mean(-1).abs() < 0.09)


def test_phase_curriculum_slot_validity():
    from random import Random

    from natlife.native_phase_data import additional
    from natlife.native_trace_fit import labels

    r = Random(31969)
    for _ in range(130):
        for e, q in additional(r):
            assert labels(e)[0] == (2 if e[1] else 0)
            assert labels(q)[0] == (1 if q[1] else 0)
            if q[1]:
                assert q[1][0][:3] in [f[:3] for f in e[1]]
