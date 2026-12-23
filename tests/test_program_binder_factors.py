"""The semantic reader is independent of execution, cases and program IDs."""

import torch

from natlife.program_binder import DIM, pad, vector, vocabulary
from natlife.program_binder_diagnostics import first_difference
from natlife.program_binder_factors import FactoredBinder
from natlife.program_binder_reader import FIELDS


def test_factor_memory_freezes_reader_and_keeps_gradient_paths():
    torch.set_num_threads(1)
    torch.manual_seed(317)
    questions = ["有一列整数，返回总和。", "输入下标 i 和 j，求差。"]
    words = vocabulary(questions)
    symbols = [(), (), ("root", 1), ("load", "a0_0")]
    widths = [2] * len(FIELDS)
    model = FactoredBinder(max(words.values()) + 1, 6, symbols, 3, widths)
    model.train()
    assert not model.reader.training
    inputs = pad([vector(q, words) for q in questions])
    summary, keys, values, mask = model.encode(inputs)
    assert keys.shape == (2, DIM, inputs.shape[1] + len(widths))
    assert values.shape == (2, inputs.shape[1] + len(widths), DIM)
    assert not mask[:, -len(widths):].any()
    objective = summary[:, 2].sum() + keys.square().mean() + values.square().mean()
    objective.backward()
    assert all(not p.requires_grad and p.grad is None for p in model.reader.parameters())
    assert all(p.grad is not None for p in model.factor_summary.parameters())
    assert all(p.grad is not None for p in model.projections.parameters())
    model.use_factors = False
    assert model.encode(inputs)[1].shape[-1] == inputs.shape[1]


def test_ablation_does_not_change_model_state():
    torch.manual_seed(57)
    model = FactoredBinder(9, 2, [(), (), ("root", 1)], 4, [2, 3, 4])
    model.eval()
    x = torch.randint(1, 8, (4, 9, 4))
    with torch.inference_mode():
        original = model.encode(x)
        model.use_factors = False
        no_factors = model.encode(x)
        model.use_factors = True
        restored = model.encode(x)
    assert not torch.equal(original[0], no_factors[0])
    assert all(torch.equal(a, b) for a, b in zip(original, restored, strict=True))


def test_first_divergence_classifies_binding_without_access_to_reference_at_decoding():
    first = ("root", "solve", ("root", 2))
    x = ("expr", "rhs", ("load", "a0_0"))
    y = ("expr", "rhs", ("load", "a0_1"))
    assert first_difference([first, x], [first, y]) == ("binding", 1)
    assert first_difference([first, x], [first, x]) == ("match", 2)
    assert first_difference([], [first, x]) == ("invalid_derivation", 0)
    assert first_difference([first], [first, x]) == ("truncated_or_extended", 1)


def test_paired_report_preserves_denominators():
    from natlife.program_binder_compare import paired, successes

    old = [False, False, True, True]
    new = [True, False, True, False]
    score = paired(old, new, {"x": list(range(4))})
    assert score["x"] == dict(questions=4, retained=1, gained=1, lost=1, neither=1)
    assert successes({"sample": {0: [0, 1], 1: [2, 3]}}, old)["sample"] == [False, True]


def test_warehouse_questions_preserve_direction_and_threshold():
    from natlife.order_program import Relation
    from natlife.program_binder_shift import equation, wording

    assert equation("forward2") == "stock[j] - 2 * stock[i]"
    assert equation("backward3") == "stock[i] - 3 * stock[j]"
    assert equation("double_r") == "2 * stock[j] - stock[i]"
    assert equation("add") == "stock[i] + stock[j]"
    q = wording(Relation("pair", "rise", "left_closed", "shortest", empty=-1))
    assert "stock, low, high" in q and "达到 low，但还不到 high" in q and "返回 -1" in q
