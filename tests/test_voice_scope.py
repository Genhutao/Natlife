from random import Random

import torch

from natlife.timeline import symbols
from natlife.turntaking import Floor
from natlife.voice_scope_course import contrast, normalize, paired
from natlife.voice_scope_eval import assess
from natlife.voice_scope_probes import PAIRS, reserved


def test_pairs_different_meanings_and_probes():
    assert len(reserved()) == 2 * sum(map(len, PAIRS.values()))
    assert normalize("“你先别，回 话。”") == normalize("你先别回话")
    cues = set()
    for lesson in (paired, contrast):
        r = Random(515)
        for _ in range(3000):
            a, b = lesson(r)
            assert a.cue in ("mute", "hold") and b.cue in ("ordinary", "hear")
            assert normalize(a.text) != normalize(b.text)
            assert min(len(list(symbols(s.text))) for s in (a, b)) > 0
            cues.add(b.cue)
    assert cues == {"ordinary", "hear"}


def test_initial_coupling_preserves_recurrent_projection():
    import pytest

    from natlife.initiative_model import EXTRA

    reader = Floor(detailed=True).eval()
    words = ["我还在打字", "听听你自己的意见呀"]
    with torch.no_grad():
        before = reader.distribution(words)
        reader.couple()
        logits, residual = reader.readouts(words)
        assert residual.shape == (2, len(EXTRA)) and not residual.count_nonzero()
        assert torch.allclose(logits.softmax(-1), before, atol=1e-6)
    with pytest.raises(ValueError):
        reader.couple()
    with pytest.raises(ValueError):
        Floor().couple()


def test_perception_uses_learned_signal_and_keeps_uncoupled_path():
    from types import SimpleNamespace

    from natlife.initiative_model import EXTRA
    from natlife.initiative_runtime import InitiativeSystem

    def scores(k):
        v = torch.zeros(1, len(EXTRA))
        v[:, EXTRA.index(k)] = 10
        return v

    net = InitiativeSystem(None, None, lambda *args: (scores("pause"),), None)
    assert net.perceive("示例")[0] == "pause"
    net.floor = SimpleNamespace(coupled=True, readouts=lambda *args: (None, 2 * scores("offer")))
    assert net.perceive("示例")[0] == "offer"


def test_speech_block_does_not_freeze_recurrent_read():
    model = Floor(detailed=True).eval()
    cue, act, first = model.sense(None, None)
    _, _, second = model.sense(None, first)
    assert cue == "idle" and act in model.actions
    assert first.shape == second.shape and not torch.equal(first, second)


def test_eval_includes_silence_and_recovery(monkeypatch):
    import natlife.voice_scope_eval as ev

    class Mimic:
        def __init__(self, late):
            self.late = late

        def sense(self, text, state):
            if text is None:
                return "idle", "pass" if state == self.late else "quiet", state + 1
            if text == "withhold":
                return "mute", "quiet", 0
            return "ordinary", "pass", 0

    monkeypatch.setattr(ev, "PAIRS", dict(test=(("withhold", "release"),)))
    monkeypatch.setattr(ev, "audit", lambda *_: {})
    monkeypatch.setattr(ev, "check", lambda *_: {})
    monkeypatch.setattr(ev, "DIALOGUES", ())
    for number in (0, 9, 15, 16):
        m = Mimic(number)
        row = assess(m, m)["contrasts"]["test"]
        assert row["both"] == int(number == 16)
        assert row["sequence"] == row["both"]
