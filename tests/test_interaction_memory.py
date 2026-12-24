"""Long-term preference must survive a restart without replay or a stored transcript."""

import pytest
import torch

from natlife.interaction_memory import HORIZON, Interaction
from natlife.interaction_synapses import Synapses


def history(net, observations, role="cat"):
    x = Interaction()
    for i, (day, vote) in enumerate(observations):
        x = x.observe(net, role, day, 2 * i + 1, 2 * i + 2, vote)
    return x


def test_repeated_same_date_is_one_update():
    net = Synapses()
    a = history(net, [(1, 1)])
    b = history(net, [(1, 1)] * 70)
    assert torch.equal(a.columns[0].through(net)[0], b.columns[0].through(net)[0])
    assert b.read(net, "cat", 2).days == 1
    assert not b.read(net, "cat", 2).refs
    assert b.read(net, "knight", 2).days == 0
    assert not b.advance(1 + HORIZON).columns


def test_same_day_conflict_cannot_be_settled_by_spamming():
    net = Synapses()
    a = history(net, [(1, -1), (1, 1)] + [(1, -1)] * 7)
    assert a.columns[0].vote == 0
    w, refs = a.columns[0].through(net)
    assert not w.any() and not refs
    with pytest.raises(ValueError):
        a.observe(net, "cat", 2, 17, 22, 1)
    with pytest.raises(ValueError):
        a.observe(net, "cat", 0, 19, 22, 1)


def test_payload_rejects_future_and_corruption():
    net = Synapses()
    x = history(net, [(1, 1), (2, 1), (3, 1)])
    state = x.packed()
    y = Interaction.unpack(state, 4, 6)
    assert y.read(net, "cat", 4) == x.read(net, "cat", 4)
    for day, turn in [(2, 6), (3, 5)]:
        with pytest.raises(ValueError):
            Interaction.unpack(state, day, turn)
    with pytest.raises(ValueError):
        Interaction.unpack(state * 2, 3, 6)
    state[0][1].fill_(float("nan"))
    with pytest.raises(ValueError):
        Interaction.unpack(state, 3, 6)
    assert torch.isfinite(y.columns[0].weights).all()
    assert torch.isfinite(x.columns[0].weights).all()


def test_trained_address_memory():
    try:
        net = Synapses.load()
    except FileNotFoundError:
        pytest.skip("requires local synthetic training")
    series = [(d, 1) for d in range(1, 7)]
    x = history(net, series)
    assert history(net, series[:2]).read(net, "cat", 3).choice == "unknown"
    assert history(net, series[:3]).read(net, "cat", 4).choice == "play"
    assert x.read(net, "cat", 7).choice == "play"
    assert x.read(net, "cat", 30).choice == "unknown"
    assert history(net, series + [(7, -1)]).read(net, "cat", 8).choice == "unknown"
    y = history(net, series + [(d, -1) for d in range(7, 13)])
    z = Interaction.unpack(y.packed(), 13, 24)
    assert z.read(net, "cat", 13).choice == "direct"
    assert z.read(net, "named", 13).choice == "unknown"
    state = z.packed()
    state[0][1].zero_()
    assert Interaction.unpack(state, 13, 24).read(net, "cat", 13).choice == "unknown"
