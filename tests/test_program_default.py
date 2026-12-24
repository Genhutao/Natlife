"""The optional scoring observer can decline to edit, even for an unseen word."""

from random import Random
from types import SimpleNamespace

import pytest
import torch

from natlife.program_default import OptionalOperation
from natlife.program_default_course import additions
from natlife.program_fold_course import NULL


def observer(scores, other=False):
    # Exercise the multi-head interface without a checkpoint or test programs.
    model = object.__new__(OptionalOperation)
    model.terms = {}

    def read(words):
        assert len(words) == len(scores)
        unrelated = torch.zeros(len(scores), 3)
        unrelated[:, 0 if other else -1] = 1
        return [unrelated] * 5 + [torch.tensor(scores, dtype=torch.float32)]

    model.reader = read
    return model


def test_missing_and_tied_scores_preserve_the_whole_instruction():
    text = "提交函数。允许环；至多选两项！"
    model = observer([[0, 0, 0, 0, 0], [0, 1, 2, 3, 3], [-3, -2, -2, -1, 0]])
    assert model.evidence(text) == (None, None, text)
    model.parent = SimpleNamespace(base=SimpleNamespace(generate=lambda q: (q, [1, 0, 2, 0, 1])))
    assert model.generate(text) == (text, [1, 0, 2, 0, 1, 0], None, -1)


@pytest.mark.parametrize("mixed", [True, False])
def test_choose_relative_evidence_and_preserve_joint_constraints(mixed):
    s = "第一句。第二句。第三句"
    model = observer([[12, 13, 12, 12, 12], [2, 1, 7, 1, 1], [1, 2, 3, 4, 5]], mixed)
    assert model.evidence(s) == (2, 1, s if mixed else "第一句。第三句")
    model.parent = SimpleNamespace(
        base=SimpleNamespace(generate=lambda q: (q, [2, 1, 1, 1, 3])),
        compose=lambda text, k: (text + "-" + str(k), 9),
    )
    assert model.generate(s) == ((s if mixed else "第一句。第三句") + "-2", [2, 1, 1, 1, 3, 2], 1, 9)
    assert model.generate(s, "keep")[0] == s + "-2"


def test_synthetic_lesson_has_all_operations_and_irrelevance():
    for seed in range(20):
        rows = list(additions(Random(seed)))
        assert all(len(label) == len(NULL) and text for text, label in rows)
        assert {v[-1] for _, v in rows} == set(range(5))
        assert {v[3] for _, v in rows} == {0, 1, NULL[3]}
