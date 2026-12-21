import pytest
import torch

from natlife.pair_train import expand, pair_ids
from natlife.paired_programs import examples
from natlife.paired_verify import training
from natlife.plan_program import MAX_ARGS, PlanningProgram, separation
from natlife.program_model import CONFIG


def test_only_first_disagreement_affects_margin():
    targets = torch.tensor([[0, 3, 2, 4], [0, 3, 1, 2], [0, 2, 4, 2], [0, 4, 2, 2]])
    logits = torch.zeros(4, 4, 5, requires_grad=True)
    loss = separation(logits, targets)
    loss.backward()
    for row, index in enumerate((2, 2, 1, 1)):
        g = logits.grad[row]
        assert g[index, targets[row, index]] < 0
        assert g[index, targets[row ^ 1, index]] > 0
        assert int(torch.count_nonzero(g)) == 2
    with pytest.raises(ValueError):
        separation(logits, targets[0:1].expand_as(targets))
    with pytest.raises(ValueError):
        separation(logits[:1], targets[:1])


def test_transfer_remaps_writer_arguments_and_tree():
    old = PlanningProgram(("a", "b", "c", "d", "e"), CONFIG, 32)
    new = expand(old, ("d", "f", "e", "a", "b", "c"))
    idx = [new.words.index(w) for w in old.words]
    features = [
        *range(MAX_ARGS),
        *(i + MAX_ARGS for i in idx),
        *range(MAX_ARGS + len(new.words), new.plan[-1].out_features),
    ]
    torch.testing.assert_close(old.plan[-1].weight, new.plan[-1].weight[features])
    torch.testing.assert_close(old.plan[-1].bias, new.plan[-1].bias[features])
    torch.testing.assert_close(old.revise[0].weight, new.revise[0].weight[:, features])
    assert not new.revise[0].weight[:, 1 + MAX_ARGS].any()
    torch.testing.assert_close(old.project[-1].weight, new.project[-1].weight[idx])
    torch.testing.assert_close(old.lexemes.weight, new.lexemes.weight[idx])


def test_pair_population_and_holdout_isolation():
    train = training()
    pairs = pair_ids(train)
    assert len(pairs) == len(set(pairs)) == 120
    for i, j in pairs:
        a, b = train[i], train[j]
        assert a.family == b.family
        assert (a.first == b.first) != (a.second == b.second)
        assert a.source != b.source
    with pytest.raises(ValueError):
        pair_ids(list(examples()))
