import pytest
import torch

from natlife.program_reason_course import plans, teaching_program
from natlife.program_rephrase_course import examples
from natlife.program_rephrase_fit import transplant
from natlife.program_rephrase_run import check


def test_rewrites_do_not_add_programs_or_reuse_an_input():
    a = list(examples(331, 3))
    assert a == list(examples(331, 3))
    assert len({x for x, _, _ in a}) == len(a)
    allowed = {teaching_program(k) for k in plans(False)}
    assert {code for _, code, _ in a} == allowed
    assert len(allowed) == 1200 and len(a) > 3500
    assert set(q for q, _, _ in a) != set(q for q, _, _ in examples(240, 3))
    with pytest.raises(ValueError):
        list(examples(331, 0))


def test_token_transfer_respects_permutations_and_new_compositions():
    model = torch.nn.Module()
    model.engine = torch.nn.Module()
    model.engine.words = torch.nn.Embedding(5, 1)
    base = dict(symbols=[()], tags={}, edges=0, options={})
    weights = {"engine.words.weight": torch.tensor([[0.0], [1.0], [2.0], [4.0]])}
    old = dict(**base, vocab={"盘": 2, "点": 3}, weights=weights)
    new = dict(**base, vocab={"点": 2, "盘": 3, "盘点": 4})
    assert transplant(model, new, old) == 2
    assert model.engine.words.weight.flatten().tolist() == [0, 1, 4, 2, 3]
    new["edges"] = 1
    with pytest.raises(ValueError):
        transplant(model, new, old)


def test_changed_branch_not_a_sealed_output():
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        check({"draft": []}, ["question"])
