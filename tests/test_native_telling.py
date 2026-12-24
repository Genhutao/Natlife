"""Independent signal and accounting checks without loading checkpoint files."""

from random import Random

import pytest
import torch

from natlife.native_telling_cases import PARAPHRASES, REPORTS, inputs
from natlife.native_telling_data import examples
from natlife.native_telling_probe import episode_inputs, overlap, paired
from natlife.native_trace import FIELDS
from natlife.native_trace_fit import fingerprint, labels


def test_examples_have_char_aligned_roles():
    r = Random(85172)
    topics = set()
    for _ in range(150):
        for event, question in examples(r):
            assert event[1][0][:3] == question[1][0][:3]
            assert event[1][0][-1] and not question[1][0][-1]
            for row, role in ((event, 2), (question, 1)):
                text = row[0]
                code = labels(row)
                field, *words = row[1][0]
                topics.add(field)
                assert code[:3] == [role, FIELDS.index(field), 0]
                for i, word in enumerate(words):
                    a, b = code[3 + 2 * i : 5 + 2 * i]
                    if word:
                        assert text.count(word) == 1
                        assert text[a - 1 : b] == word
                    else:
                        assert (a, b) == (0, 0)
    assert topics == {
        "emotion",
        "parcel",
        "intention",
        "heard",
        "choice",
        "preference",
        "scene",
        "meal",
    }


def test_crossed_cues_and_card_exclusion():
    assert len(REPORTS) == 8
    assert len({(a, b) for a, b, _, _ in REPORTS}) == len(REPORTS)
    assert len({p for _, _, a, b in REPORTS for p in (a, b)}) == 2 * len(REPORTS)
    for x, y, _, _ in REPORTS:
        assert any(a == x and b != y for a, b, _, _ in REPORTS)
        assert any(a != x and b == y for a, b, _, _ in REPORTS)
    seen = set(inputs())
    assert set(episode_inputs(PARAPHRASES)) <= seen
    for _, form, q, a, b in PARAPHRASES:
        assert a != b and form.count("{}") == 1
        assert a not in q and b not in q
    assert overlap({"fresh": set()}, seen)["counts"] == {"fresh": 0}
    with pytest.raises(ValueError, match="training overlap"):
        overlap({"past": {fingerprint(next(iter(seen)))}}, seen)


class AccountingOnly:
    def __init__(self, mutates):
        self.mutates = mutates
        self.reset()

    def reset(self):
        self.w = torch.zeros(1)

    def snapshot(self):
        return {"x": self.w.clone()}

    def restore(self, state):
        self.w.copy_(state["x"])

    def write(self, event):
        self.w.add_(1)
        return {"fields": ["test"], "status": "record"}

    def generate(self, question):
        if self.mutates:
            self.w.add_(1)
        return {
            "field": "test",
            "text": "甲",
            "grounded": False,
            "signal": 1,
            "action": "missing",
            "strength": 1,
            "stop": "eos",
        }


def test_unsupported_guess_is_never_supported(monkeypatch):
    monkeypatch.setattr("natlife.native_telling_probe.frames", lambda *_: [])
    cards = [("test", "答{}", "问", "甲", "乙")]
    result = paired(AccountingOnly(False), cards)["totals"]
    assert result["exact"] == 1
    assert result["supported"] == result["both"] == result["both_grounded"] == 0
    with pytest.raises(ValueError, match="changed record"):
        paired(AccountingOnly(True), cards)
