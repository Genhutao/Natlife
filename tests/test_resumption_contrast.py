"""Prediction-independent checks for the new floor lesson and its measurements."""

from random import Random

import pytest
import torch

from natlife.resumption_contrast import batch
from natlife.resumption_contrast_audit import compatible, meets, probes, route
from natlife.resumption_contrast_scope import batch as scoped
from natlife.resumption_contrast_train import checkpoint, contexts, timing_targets
from natlife.timeline import symbols
from natlife.turntaking import DETAIL_CUES, Floor


@pytest.mark.parametrize("generate", (batch, scoped))
def test_generation(generate):
    rng = Random(2158)
    rows = [row for _ in range(100) for row in generate(rng)]
    assert {label for _, label in rows} == set(DETAIL_CUES[:-1])
    assert all(0 < len(list(symbols(text))) <= 94 for text, _ in rows)
    assert len(set(rows)) == len({text for text, _ in rows})
    assert not {text for text, _ in rows}.intersection(
        text for _, _, texts, _ in probes() for text in texts
    )


def test_states_and_targets():
    net = Floor(detailed=True)
    assert contexts(net).shape == (1, 2, net.gru.hidden_size)
    labels = ["release", "interrupt", "ordinary", "hold", "hear"]
    decoded = [net.actions[x] for x in timing_targets(net, labels)]
    assert decoded == [
        "resume",
        "pass",
        "defer",
        "quiet",
        "defer",
        "pass",
        "pass",
        "pass",
        "quiet",
        "listen",
    ]
    other = Floor(detailed=True)
    other.load_state_dict(net.state_dict())
    with torch.no_grad():
        other.encoder.label[-1].weight.zero_()
        assert compatible(net, other)
        other.choose.weight.zero_()
        assert not compatible(net, other)


def test_pending_survives_pause_and_clears_when_superseded():
    class Fake:
        def __init__(self, label):
            self.label = label

        def sense(self, text, state):
            return self.label, text or "quiet", state

    out = route(
        Fake("base"),
        Fake("expert"),
        ("quiet", "defer", None, "quiet", "resume", "quiet", "defer", "pass", "resume"),
    )
    assert out[4] == ("expert", "resume", 1)
    assert out[5] == ("base", "quiet", None)
    assert out[-1] == ("base", "resume", None)
    assert not meets("resume", "pass")
    assert not meets("defer", "quiet")
    assert not meets("pass", "withhold")


@pytest.mark.parametrize("name", ("n1_resumption", "n1_resumption_contrast/other", "../new"))
def test_guards_original_weights(name):
    with pytest.raises(ValueError):
        checkpoint(name)
