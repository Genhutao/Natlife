from random import Random

import pytest
import torch

from natlife.afterthought import Choice
from natlife.afterthought_train import batch as decision_batch
from natlife.cast_memory import decode_payload, encode_payload
from natlife.cast_memory_train import CUES
from natlife.narrative import NextPart
from natlife.narrative_train import batch as story_batch
from natlife.neural_dialogue import entity_tensor


def test_sparse_payload_preserves_unicode_turn_and_confidence():
    token = entity_tensor("木茶壶")
    word, turn = decode_payload(encode_payload(token, 2**30 + 33) * 0.56)
    assert torch.equal(token, word) and turn == 2**30 + 33
    with pytest.raises(ValueError):
        encode_payload(token, 2**32)


def test_choices_have_gradient_and_do_not_mutate_evidence():
    policy = Choice(CUES)
    *inputs, truth = decision_batch(Random(3371), CUES, 48)
    copy = inputs[-1].clone()
    y, style = policy(*inputs)
    assert torch.equal(inputs[-1], copy)
    torch.nn.functional.cross_entropy(y, truth).backward()
    assert policy.keys.grad.abs().sum() > 0


def test_streaming_narrative_matches_full_path_and_preserves_branches():
    x, truth = story_batch(Random(39111), CUES, 12)
    net = NextPart(CUES)
    whole, final = net(x)
    left, first = net(x[:, :3])
    before = first.clone()
    right, state = net(x[:, 3:], first)
    torch.testing.assert_close(whole, torch.cat((left, right), dim=1))
    torch.testing.assert_close(final, state)
    assert torch.equal(first, before)
    torch.nn.functional.cross_entropy(whole.transpose(1, 2), truth).backward()
    assert net.recurrent.weight_hh_l0.grad.abs().sum() > 0
