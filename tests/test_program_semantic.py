"""Development safeguards. Candidate Python is never executed in host tests."""

import ast
from itertools import product
from pathlib import Path

import pytest
import torch

from natlife.program_semantic import Writer
from natlife.program_semantic_course import lessons, teaching_program
from natlife.program_semantic_eval import EXTERNAL, PRODUCTS, oracle, vectors
from natlife.program_semantic_fit import STORE, has_intervention, pos_table


def test_no_teacher_for_products():
    singles = list(lessons())
    assert len(singles) == len(set(singles)) == 36
    assert all(not (f[1] and f[3]) for f in singles)
    assert len(set(PRODUCTS)) == 64 and set(EXTERNAL) <= set(PRODUCTS)
    for item in PRODUCTS:
        with pytest.raises(ValueError):
            teaching_program(item)


def test_cannot_explain_with_correlated_channel():
    # The second column changes in lockstep, so the first has no causal witness.
    rows = {((0, 0), 5), ((1, 1), 6)}
    assert not has_intervention(rows, 0)
    rows.add(((1, 0), 6))
    assert has_intervention(rows, 0)
    assert not has_intervention(rows | {((2, 3), 6)}, 0)


def test_context_split_is_derived_from_elementary_programs():
    from natlife.program_semantic_course import WIDTHS
    records = [(key, teaching_program(key)) for key in lessons()]
    vocab, gates, size, xy, n = pos_table(records, WIDTHS)
    assert n > len(gates) and len(vocab) < size
    assert len(set(xy[0].tolist())) == len(xy[0])
    assert set(x for x, _ in gates.values()) == {-1, 0, 1, 2, 3, 4}


@pytest.mark.parametrize("idx", range(0, len(EXTERNAL), 2))
def test_external_pair_distinguishability(idx):
    left, right = EXTERNAL[idx:idx+2]
    assert sum(x != y for x, y in zip(left, right)) == 1
    a, b = vectors(left), vectors(right)
    assert [x for x, y in a] == [x for x, y in b]
    assert any(y != z for (_, y), (_, z) in zip(a, b))


def test_oracle_against_walk_enumeration():
    # One-way two-edge cycle. Each candidate walk ends after an odd number of steps.
    for reverse, discount, strict, monitor, peak in PRODUCTS:
        if reverse:
            continue
        fields = reverse, discount, strict, monitor, peak
        for k, first, second in product(range(3), (0, 3, 6), (0, 5)):
            costs = []
            for steps in (1, 3, 5):
                seq = ([first, second] * 3)[:steps]
                if monitor == 1 or (monitor == 4 and 0 not in seq):
                    continue
                if monitor == 3 and any(a % 2 and b % 2 for a, b in zip(seq, seq[1:])):
                    continue
                for mask in product((0, 1), repeat=steps):
                    if sum(mask) > k or (strict and sum(mask) != k):
                        continue
                    spent = [p if not flag else (0 if discount == 1 else p//2) for p, flag in zip(seq, mask)]
                    costs.append((max if peak else sum)(spent))
            args = [2, [[0, 1, first], [1, 0, second]], 0, 1, k]
            assert oracle(fields, args) == min(costs, default=-1)


def test_checkpoint_decodes_without_renderer(monkeypatch):
    path = STORE / "program_semantic_v2.pt"
    if not path.exists():
        pytest.skip("requires fitted local checkpoint")
    data = torch.load(path, map_location="cpu", weights_only=True)
    model = Writer(data["fitted"])
    targets = [(key, teaching_program(key)) for key in lessons()]
    monkeypatch.setattr("natlife.program_semantic_course.teaching_program", None)
    assert all(model.decode(key) == text for key, text in targets)
    for fields in PRODUCTS:
        tree = ast.parse(model.decode(fields))
        assert len(tree.body) == 1 and tree.body[0].name == "solve"


def test_modules_keep_authored_text_out_of_training():
    root = Path(__file__).resolve().parents[1] / "natlife"
    for suffix in ("", "_course", "_fit", "_local"):
        tree = ast.parse((root / f"program_semantic{suffix}.py").read_text(encoding="utf8"))
        forbidden = ("program_semantic_blind", "program_semantic_run", "program_semantic_eval")
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").endswith(forbidden)
            elif isinstance(node, ast.Import):
                assert not any(alias.name.endswith(forbidden) for alias in node.names)

