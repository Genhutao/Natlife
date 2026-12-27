from random import Random
from unittest.mock import patch

import pytest
import torch

from natlife.listening_branched import Branched
from natlife.listening_consolidate import divergence, loss
from natlife.listening_edits import EditEncoder
from natlife.listening_turns import examples
from natlife.quantity_net import code


def test_reviewer_never_runs_when_reading_an_initial_observation():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(9622)
        a, b = EditEncoder().eval(), EditEncoder().eval()
        with pytest.raises(ValueError):
            Branched(a, b)
        b.words.load_state_dict(a.words.state_dict())
        both = Branched(a, b).eval()
        assert both.observe.words is both.revisit.words
        texts = ["我说的是另一件事。", "这次也有我的份。"]
        events = ["alone", "invited"]
        with patch.object(b, "multi", wraps=b.multi) as reviewer:
            assert both.read(texts) == a.read(texts)
            for x, y in zip(both.joint(*code(texts)), a.joint(*code(texts)), strict=True):
                torch.testing.assert_close(x, y)
            reviewer.assert_not_called()
            edits = both.edits(texts, events)
            assert reviewer.call_count == 1
            assert edits == b.edits(texts, events)


def test_teachers_have_no_gradient_and_masked_keys_never_count():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(12379)
        a, b, current = (EditEncoder().eval() for _ in range(3))
        batch = list(examples(Random(817)))
        for rows in (batch, [x for x in batch if not x[-1]]):
            current.zero_grad(set_to_none=True)
            value = loss(current, a, b, rows)
            assert torch.isfinite(value)
            value.backward()
            assert not any(p.grad is not None for m in (a, b) for p in m.parameters())
            assert current.meaning.weight.grad.abs().max() > 0
            assert current.fuse[0].weight.grad.abs().max() > 0
        x, y = torch.randn(5, 2, 6), torch.randn(5, 2, 6)
        pad = x.new_full((5, 2, 10), -1e4)
        torch.testing.assert_close(
            divergence(x, y), divergence(torch.cat((x, pad), -1), torch.cat((y, pad), -1))
        )
