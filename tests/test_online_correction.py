"""Weight updates are real, bounded, reversible and local to the caller."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from natlife.dialogue_state import SIGNALS, N
from natlife.online_correction import OPTIONS, Adaptation


@pytest.fixture()
def adapter():
    return Adaptation.empty(
        SimpleNamespace(pool=SimpleNamespace(weight=torch.ones(1)), config=SimpleNamespace(d_model=16))
    )


def test_locality_and_relabelling(adapter):
    x = torch.eye(64)[:2]
    base = torch.zeros((2, N))
    sad = adapter.update(x[:1], base[:1], "sad")
    assert adapter.rank == 0 and sad.parameters == 64 + N and set(OPTIONS) <= set(SIGNALS)
    assert sad.apply(x, base)[0].argmax() == SIGNALS.index("sad")
    assert torch.equal(sad.apply(x, base)[1], base[1])
    happy = sad.update(x[:1], base[:1], "happy")
    assert sad.rank == happy.rank == 1
    assert happy.apply(x, base)[0].argmax() == SIGNALS.index("happy")
    assert sad.apply(x, base)[0].argmax() == SIGNALS.index("sad")


def test_bounded_capacity_reject_invalid(adapter):
    keys = torch.eye(64)
    base = torch.zeros((1, N))
    for key in keys[:37]:
        adapter = adapter.update(key[None], base, "angry")
    assert adapter.rank == 32 and torch.equal(adapter.directions, keys[5:37])
    assert torch.equal(adapter.apply(keys[:1], base), base)
    for key, label in (
        (keys[:1], "idle"),
        (keys[:2], "listen"),
        (keys[:1] * float("nan"), "listen"),
        (keys[:1] * 0, "listen"),
    ):
        with pytest.raises(ValueError):
            adapter.update(key, base, label)


def test_no_eviction_for_already_correct_feedback(adapter):
    x = torch.eye(64)
    z = torch.zeros(1, N)
    current = adapter.update(x[:1], z, "angry", limit=1)
    y = F.one_hot(torch.tensor([SIGNALS.index("happy")]), N).float() * 12
    again = current.update(x[1:2], y, "happy", limit=1)
    assert torch.equal(again.directions, current.directions)
    assert torch.equal(again.delta, current.delta)
