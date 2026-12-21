"""Small synthetic controls. Every Python proposal is treated as data."""

import pytest
import torch

from natlife.induction_codec import Codec, pack
from natlife.induction_dual_eval import select
from natlife.induction_interface import InputRoles
from natlife.induction_mixture import Mixture, Router, combine, fit, review
from natlife.induction_mixture import describe as uncertainty
from natlife.induction_model import Induction
from natlife.induction_sections import canonical_intent, describe
from natlife.induction_transfer import apprentice, imitate, targets


def models():
    texts = [
        "给定 x 和 y，求 x 与 y 的和。",
        "给定 l 和 r，求 l 与 r 的和。",
        "给定 a 和 b，求 a 与 b 的和。",
    ]
    sources = ["def solve(_arg0, _arg1):\n    return _arg0 + _arg1"]
    codec = Codec.fit([*texts, "给定 x 和 y，计算 x 减 y。"], sources)
    teacher = Induction(len(codec.inputs) + 2, len(codec.words), d=40).eval()
    reader, alternate = apprentice(teacher, codec, texts)
    return teacher, codec, reader, alternate, texts


def test_canonical_identity_repeated_not_merged():
    assert canonical_intent("合并 a 和 b，再加 a") == canonical_intent("合并 _k1 和 a，再加 _k1")
    assert canonical_intent("合并 a 和 b，再加 b") != canonical_intent("合并 a 和 b，再加 a")
    assert canonical_intent("Count letters before alpha.") == "Count letters before alpha."
    assert canonical_intent("返回 2 加 n") != canonical_intent("返回 3 加 n")


def test_sections_distinguish_prefix_result_and_operation():
    p = "def solve(a):\n    items = list(a)\n    items.reverse()\n    return len(items)"
    q = p.replace("len(items)", "sum(items)")
    one = describe(p)
    two = describe(q)
    assert len(one) == 5 and one[3] != two[3] and one[4] != two[4]
    assert all(one)
    with pytest.raises(ValueError):
        describe("plain text")


def test_derived_reader_can_change_without_updating_decoder_or_teacher():
    torch.manual_seed(7931)
    teacher, codec, reader, alt, texts = models()
    assert all(not p.requires_grad for p in reader.recurrent.parameters())
    assert reader.spelling.weight.data_ptr() != teacher.spelling.weight.data_ptr()
    assert alt.question(texts[0]) == alt.question(texts[1])
    assert codec.question(texts[0]) != codec.question(texts[1])
    goal = targets(teacher, codec, texts)
    loss = imitate(reader.read(*pack([alt.question(q) for q in texts])), goal)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is None for p in teacher.parameters())
    assert reader.spelling.weight.grad is not None
    assert reader.output[1].weight.grad is None


def test_router_is_invariant_to_joint_output_alphabet_permutation():
    torch.manual_seed(93)
    a = torch.randn(6, 3, 17).log_softmax(-1)
    b = torch.randn_like(a).log_softmax(-1)
    order = torch.randperm(17)
    assert torch.allclose(uncertainty(a, b), uncertainty(a[..., order], b[..., order]), atol=1e-6)
    gate = torch.tensor([[-12.0], [0.0], [12.0]])
    mixed = combine(a, b, gate)
    assert torch.allclose(mixed.exp().sum(-1), torch.ones(6, 3), atol=1e-6)
    assert torch.allclose(mixed[:, 0].exp(), b[:, 0].exp(), atol=1e-5)
    assert torch.allclose(mixed[:, -1].exp(), a[:, -1].exp(), atol=1e-5)


def test_router_learns_to_switch_when_different_experts_are_correct():
    torch.manual_seed(819)
    x = torch.randn(140, 18)
    preferred = x[:, :1] >= 0.0
    a = torch.where(preferred, -0.02, -4.0)
    b = torch.where(preferred, -4.0, -0.02)
    r = fit(Router(), (x, a, b), steps=110)
    report = review(r, (x, a, b))
    assert report["routed"] < report["equal"] < min(report["teacher"], report["transfer"])


def test_mixed_recurrent_bundle_is_beam_compatible():
    torch.manual_seed(8341)
    teacher, codec, reader, alt, texts = models()
    model = Mixture(teacher, codec, reader, alt, InputRoles().eval(), Router().eval())
    with torch.inference_mode():
        memory, _ = model.read(texts)
        tokens = torch.ones(3, 2, dtype=torch.long)
        together, _ = model.write_tokens(memory, tokens)
        _, state = model.write_tokens(memory, tokens[:, :1])
        assert len(state) == 4
        second, _ = model.write_tokens(memory, tokens[:, 1:], state)
        assert torch.allclose(together[:, 1], second[:, 0], atol=2e-5)


def test_choose_first_viable_beam_only():
    first = "def solve(a):\n    return len(a)"
    later = "def solve(a):\n    return sum(a)"
    code, done, trace = select([("broken", True), (first, True), (later, True)], {}, "mixture")
    assert done and "len(" in code and trace["chosen"] == "mixture"
    assert trace["viable"] == 2 and trace["rejected"] == 1
    _, done, trace = select([("broken", False)], {}, "mixture")
    assert not done and trace["chosen"] == "unfiltered"
