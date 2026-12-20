"""Safety against evaluation leakage and silent changes in the speaker/incident interface."""

from collections import Counter
from datetime import date
from random import Random

import pytest
import torch

from natlife.affect_audit import groups
from natlife.affect_data import partition, sample
from natlife.coherence import Coherence
from natlife.coherence_train import draw as mixed
from natlife.coherence_train import lexical_statistics
from natlife.concept_train import ROOT
from natlife.dialogue_state import MOODS, SIGNALS, Deliberation, N
from natlife.neural_dialogue import Conversation, NeuralDialogue, update_incident
from natlife.speaker_data import draw
from natlife.timeline import batch_text, symbols


def test_forbidden_incidents_and_forms():
    known, unknown = partition()
    assert len(known) == 72 and len(unknown) == 24
    assert {row[1] for row in known}.isdisjoint(row[1] for row in unknown)
    assert Counter(row[0] for row in unknown) == {key: 4 for key in MOODS[1:]}
    held = {q for rows in groups().values() for q, m, c in rows}
    assert len(held) == 168
    rng = Random(129)
    for fn in (sample, mixed, draw):
        for _ in range(2048):
            text, signal, name, index = fn(rng)
            assert text not in held and signal in SIGNALS
            assert len(list(symbols(text))) <= 94 and 0 <= index <= len(known)
            if index:
                assert known[index - 1][0] == signal
            if name:
                assert name in text


def test_incident_follows_the_same_neural_write_gate_and_decay():
    m = Deliberation()
    x = torch.nn.functional.one_hot(torch.tensor([SIGNALS.index("sad")]), N).float()
    choice = m(x, m.start())
    feature = torch.zeros(1, 12)
    value = torch.randn(1, 12)
    a = update_incident(feature, value, choice)
    torch.testing.assert_close(a, value.softmax(-1) * choice.gate[0, 0].sigmoid())
    assert update_incident(None, None, choice) is None
    torch.testing.assert_close(update_incident(a, None, choice), a * choice.update[:, 0:1])
    assert feature.count_nonzero() == 0


def test_learned_evidence_transfer_is_padding_invariant():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        m = Coherence(events=73).eval()
        lexical_statistics(m)
        assert m.calibration.tone.sum() == 72
        q = "这件事我有点失落。"
        first = m.sense(*batch_text([q]), features=True, return_event=True)
        batch = m.sense(*batch_text([q, "这是另一个话题。" * 6]), features=True, return_event=True)
        for plain, padded in zip(first, batch, strict=True):
            torch.testing.assert_close(plain, padded[:1], atol=1e-4, rtol=1e-4)
    finally:
        torch.set_num_threads(original)


def test_incident_does_not_leak_across_turn_correction():
    if not (ROOT / "adapters" / "n1_attentive.pt").exists():
        pytest.skip("local weights missing")
    original = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        system = NeuralDialogue.load("n1_attentive")
        c = Conversation(system)
        day = date(2028, 1, 1)
        row = c.step("我在群里约饭没人回，好想有人陪陪我。", day)
        assert row["turn"] == 1 and row["signal"] == "lonely"
        before = c.incident.clone()
        corrected, revision = c.correct(1, "listen")
        assert revision["signal"] == "listen" and corrected.incident.count_nonzero() == 0
        assert torch.equal(corrected.rollback(1).incident, before)
        assert Conversation(system).incident.count_nonzero() == 0
    finally:
        torch.set_num_threads(original)
