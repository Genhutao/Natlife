"""Do not execute any generated program in these grammar tests."""

from itertools import product

import pytest
import torch

from natlife.compositional_stage import align, grammar, supported, tokens
from natlife.compositional_stage_fit import screen, unique
from natlife.compositional_stage_tree import (
    extraction,
    fit,
    join,
    ties,
    units,
)
from natlife.compositional_stage_tree import supported as supported_lines
from natlife.induction_train import Program
from natlife.program_provenance import structural


def row(source, text="test"):
    return Program(source, source, [text], 1, [], structural(source))


def samples(conditional):
    for i, j in product(range(4), repeat=2):
        if i == j:
            continue
        body = "    if t > 8:\n        t-=1\n" if conditional else ""
        src = f"def solve(x):\n    t=x+{i}\n{body}    return t*{j}"
        yield row(
            src,
            ("过滤" if conditional else "普通")
            + "位置"
            + "甲乙丙丁"[i]
            + "，计算"
            + "南北东西"[j]
            + "项",
        )


def test_lines_roundtrip_and_parameter_canonicalization():
    for record in samples(True):
        form, parts = units(record.source)
        assert structural(join(form, parts)) == record.label
        assert units(record.source.replace("x", "z")) == (form, parts)
    assert units("def solve(x):\n    return x") is None
    assert units("def other(x):\n    return x") is None


def test_cell_pruning_and_linkage():
    records = [("a", "x"), ("b", "y"), ("a", "y"), ("b", "x")]
    assert set(supported_lines(records + [("z", "x"), ("z", "v")], 2)) == set(records)
    assert supported_lines([("a", "x")] * 99, 2) == []
    assert ties([(x, 1 if x == "a" else 0, y, "r") for x, y in records]) == [(0, 1), (2,)]
    with pytest.raises(ValueError):
        supported_lines([], 1)
    assert supported([["a", "a", "b", "b"], ["x", "y", "x", "y"]]) == list(range(4))


def test_training_multiplicity_is_not_independent_evidence():
    p = next(samples(False))
    alias = row(p.source.replace("x", "alt"), "different expression")
    assert alias.label == p.label
    examples = unique([p, p, alias])
    assert len(examples) == 1
    assert examples[0].statements == ["普通位置甲，计算北项", "different expression"]
    assert not list(extraction([p, alias] * 100))
    assert not list(extraction(list(samples(False))[:2] * 100))


def test_columns_preserve_multisite_ties_and_roundtrip():
    examples = list(samples(True))
    columns = align([tokens(e.source) for e in examples])
    kept = supported(columns)
    generated, choices = grammar(columns, kept)
    assert len(generated.widths) == 2
    for i, k in zip(kept, choices, strict=True):
        assert structural(generated.apply(k)) == examples[i].label
    with pytest.raises(ValueError):
        generated.apply([0])
    with pytest.raises(ValueError):
        generated.apply([-1, 2])
    # Correlated sites alone must not be a single-answer switch.
    assert grammar([["a", "a", "b", "b"], ["x", "x", "y", "y"]], range(4))[0] is None


def test_cross_layout_generation_and_intervention():
    data = [*samples(False), *samples(True)]
    net, stats = fit(data)
    assert stats["layouts"] == 2 and stats["max_choices"] == 2
    assert torch.isfinite(net.maps).all()
    prompts = ["普通位置甲，计算南项", "过滤位置甲，计算南项"]
    original = list(net.generate(prompts))
    revised = list(net.generate(prompts, intervene=True))
    for i, (program, _, axes, rank) in enumerate(original):
        assert rank == 0 and axes == 2
        assert structural(program) not in {p.label for p in data}
        assert ("if t" in program) == bool(i)
        assert "x + 0" in program or "_arg0 + 0" in program
        assert "return t * 0" in program
        assert revised[i][0] != program


def test_do_not_split_confidence_ties():
    rows = [("x", 0.8, True), ("y", 0.7, True), ("z", 0.7, False)]
    assert screen(rows) == 0.8
    assert screen([("x", 0.1, False)]) > 1
