"""Training-only integrity checks. The authored source remains inert text."""

import ast
import io
import json
import tokenize
from collections import Counter, defaultdict

import pytest

from natlife import algorithm_lessons as lessons


def test_algorithm_samples_are_distinct_and_training_only():
    assert not list(lessons.samples(True))
    assert not list(lessons.samples(held_out=True))
    rows = list(lessons.samples())
    assert len(rows) == 13 * 24 * 4
    assert len({q for q, _, _ in rows}) == len(rows)
    by_program = defaultdict(list)
    for q, src, family in rows:
        assert 0 < len(q) <= 380
        assert src.startswith("def solve(") and src.endswith("\n")
        assert src.splitlines()[0][4:-1] in q
        by_program[src].append((q, family))

    assert len(by_program) == 312
    families = Counter()
    for src, variants in by_program.items():
        assert len(variants) == 4
        assert len({family for _, family in variants}) == 1
        assert sum(q.startswith("Implement ") for q, _ in variants) == 1
        assert sum(any("\u4e00" <= c <= "\u9fff" for c in q) for q, _ in variants) == 3
        families[variants[0][1]] += 1
        parsed = ast.parse(src)
        assert len(parsed.body) == 1
        function = parsed.body[0]
        assert isinstance(function, ast.FunctionDef) and function.name == "solve"
        tokens = list(tokenize.generate_tokens(io.StringIO(src).readline))
        assert len(tokens) <= 400
    assert len(families) == 13 and set(families.values()) == {24}


def test_all_training_vectors_match_declared_argument_shapes():
    by_program = dict.fromkeys(src for _, src, _ in lessons.samples())
    n_cases = 0
    for src in by_program:
        arity = len(ast.parse(src).body[0].args.args)
        cases = lessons.examples(src)
        assert len(cases) >= 7
        assert all(type(args) is list and len(args) == arity for args, _ in cases)
        n_cases += len(cases)
        json.dumps(cases, allow_nan=False)
    assert n_cases >= 3200
    with pytest.raises(ValueError, match="unknown algorithm lesson"):
        lessons.examples("def solve(a):\n    return a\n")


def test_vectors_are_reproducible_and_isolated():
    examples = lessons.examples
    selections = {}
    for _, program, family in lessons.samples():
        selections.setdefault(family, program)
    for program in selections.values():
        actual = examples(program, 12)
        assert actual == examples(program, 12)
        assert actual != examples(program, 14)
        actual[0][0].clear()
        assert examples(program, 12)[0][0]


def test_integer_and_string_oracles():
    # 10, 20, ..., 90, 101 each have a single zero. 100 is excluded.
    assert lessons._digit_gold((False, True, False, 2), 101, 0, 1) == [10, 551]
    assert lessons._digit_gold((True, False, False, 0), 1, 1, 1) == 0
    assert lessons._trie_gold((True, True, True, 2), ["", "A", "a", "da"], ["da", "DA", "a", ""]) == [
        6,
        6,
        1,
        0,
    ]
    assert lessons._edit_gold((True, True, False, 1), "ab", "BA", 2, 4) == [8, 4, 1]
    assert lessons._edit_gold((False, False, True, 2), "ab", "", 5, 2) == [0, 2, 4]
    assert lessons._palindrome_gold((True, True, True, 2), "aaAa", 2) == [0, 1, 2, 1]
    assert lessons._palindrome_gold((False, False, False, 1), "aba", 3) == 6
    assert lessons._zeta_gold((True, True, True, 2), 3, [5, 7, 7, 6], [4, 7, 2]) == [7, 0, 5]


def test_graph_and_tree_oracles():
    p = [-1, 0, 1, 1]
    fees = [5, 6, 7, 9]
    queries = [[3, 0], [3, 1], [3, 2], [3, 3]]
    assert lessons._lift_gold((True, True, True, 0), p, fees, queries) == [0, 6, 11, -1]
    assert lessons._lift_gold((False, False, True, 1), p, fees, queries) == [0, 9, 15, 15]
    edges = [[0, 1, 3], [1, 2, 4]]
    assert lessons._reroot_gold((True, True, False, 0), [-1, 9, 2], edges) == [14, 5, -7]
    colors = [[0, 1, 0], [1, 2, 1], [1, 2, 0], [2, 3, 1]]
    assert lessons._color_gold((False, False, True, 0), 4, colors, 0, 0) == [0, 0, 0, 1]
    assert lessons._color_gold((True, True, False, 2), 4, colors, 3, 0) == [1, 2, 3]
    arcs = [[0, 0], [0, 1], [1, 2], [2, 1], [2, 3]]
    assert lessons._scc_gold((False, True, False, 2), [-1, 1, 2, 4], arcs) == [-1]
    assert lessons._scc_gold((True, True, True, 0), [-1, 1, 2, 4], arcs) is None


def test_optimization_oracles_and_ties():
    assert lessons._capacity_gold((False, True, True, 2), [0, -1, 0, 0], 3, 2, 8) == [2, 4]
    assert lessons._capacity_gold((False, True, True, 1), [0, -1, 0, 0], 3, 2, 8) == [8, 2]
    assert lessons._capacity_gold((False, True, False, 0), [1, 2, 3], 1, 2) is None
    jobs = [[0, 1, 1], [0, 1, 1], [1, 2, 1], [0, 2, 2]]
    assert lessons._interval_gold((True, False, False, 2), jobs) == [2, 3]
    assert lessons._interval_gold((False, False, False, 2), jobs) == [2, 1]
    assert lessons._permute_gold((False, True, False, 0), [1, 2, 1], 1) == 2
    assert lessons._permute_gold((False, True, True, 1), [1, 2, 1], 1) == [[1, 2, 1]]
    assert lessons._permute_gold((True, True, True, 2), [1, 2, 1], 1) == 0
    assert lessons._median_gold((True, True, False, 2), [-5, 4, 0]) == [[0, 9], [4, 4], [0, 0]]


def test_equal_cards_keep_multiplicity_in_global_value_order():
    values = lessons._permute_gold((False, True, False, 1), [1, 1, 2], 0)
    assert values == [[1, 1, 2]] * 2 + [[1, 2, 1]] * 2 + [[2, 1, 1]] * 2
    assert lessons._permute_gold((False, True, True, 1), [1, 1, 2], 0) == values[::2]
