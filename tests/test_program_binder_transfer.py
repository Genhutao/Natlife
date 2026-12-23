"""Matched synthetic measurements and artifact invariants. No code execution."""

from __future__ import annotations

import json

import pytest
import torch

from natlife.continual import digest
from natlife.order_program import AFFINE, Relation
from natlife.program_binder_fit import RESULTS, path
from natlife.program_binder_transfer import expression, pair_metric, tournament


def test_all_signed_equations_use_earlier_and_later_operands_in_order():
    expected = {
        "rise": "points[j]-points[i]", "fall": "points[i]-points[j]",
        "add": "points[i]+points[j]", "forward2": "points[j]-2*points[i]",
        "backward2": "points[i]-2*points[j]", "forward3": "points[j]-3*points[i]",
        "backward3": "points[i]-3*points[j]", "double_l": "2*points[i]-points[j]",
        "double_r": "2*points[j]-points[i]",
    }
    assert {key: expression(key) for key in AFFINE} == expected
    assert expression("absolute") == "abs(points[i]-points[j])"


def test_tournament_wording_distinguishes_open_edges_and_output():
    a = tournament(Relation("pair", "add", "left_closed", "number"))
    b = tournament(Relation("pair", "add", "right_closed", "number"))
    assert a.replace("l <= v < r", "l < v <= r") == b and a != b
    assert "-1" in tournament(Relation("pair", "absolute", "ge", "longest", empty=-1))
    assert "998244353" in tournament(Relation("pair", "add", "below", "gap_total", mod=998244353))


def test_paired_metrics_count_misses_and_do_not_pool_successes():
    def row(hit):
        return dict(
            status="small_cases_passed" if hit else "wrong", passed=24 if hit else 3, total=24,
            answer="def solve(a):\n    return len(a)", static=True, origin=dict(overlap=False),
        )

    first = [row(i % 2 == 0) for i in range(24)]
    second = [row(i % 4 in (1, 2)) for i in range(24)]
    stats = pair_metric(first, second)
    assert stats["both"] == stats["lost"] == stats["gained"] == stats["neither"] == 6
    assert stats["narrative"] == stats["original"] == 12
    assert stats["total"] == 576
    with pytest.raises(ValueError):
        pair_metric(first, second[:-1])


def test_local_reader_update_leaves_program_writer_byte_identical():
    previous = path("b", ".pt")
    current = path("c", ".pt")
    if not previous.exists() or not current.exists():
        pytest.skip("local private checkpoints absent")
    torch.set_num_threads(1)
    base = torch.load(previous, weights_only=True, map_location="cpu")
    trained = torch.load(current, weights_only=True, map_location="cpu")
    for key in ("options", "symbols", "tags", "vocab", "edges"):
        assert trained[key] == base[key]
    changed = [k for k, v in trained["weights"].items() if not torch.equal(v, base["weights"][k])]
    assert changed and all(k.startswith("reader.") for k in changed)
    assert changed == trained["report"]["changed_tensors"]
    report = json.loads(path("c_training", ".json", RESULTS).read_text(encoding="utf8"))
    assert report["parent"] == digest(previous)
    assert report["sha256"] == digest(current)
    assert report["auxiliary"]["exposure"] == digest(path("c_exposure", ".json"))
    assert max(trained["vocab"].values()) < trained["weights"]["words.weight"].shape[0]


def test_bridge_is_reproducible_and_does_not_supply_program_source():
    from random import Random

    from natlife.order_course import held, language
    from natlife.order_program import FOLDS
    from natlife.program_binder_bridge import separated

    a, b = Random(211), Random(211)
    plans = [p for p in language() if not held(p) and p.view in ("pair", "span") and p.reduce in FOLDS]
    assert len(plans) == 1151
    for plan in plans:
        sentence = separated(plan, a)
        assert sentence == separated(plan, b)
        assert "def solve" not in sentence and "return " not in sentence
        assert not plan.mod or str(plan.mod) in sentence


@pytest.mark.parametrize("tag", ["c", "d"])
def test_surface_only_models_share_frozen_action_generator(tag):
    source = path("b", ".pt")
    update = path(tag, ".pt")
    if not source.exists() or not update.exists():
        pytest.skip("local private checkpoints absent")
    torch.set_num_threads(1)
    parent = torch.load(source, map_location="cpu", weights_only=True)
    child = torch.load(update, map_location="cpu", weights_only=True)
    assert set(parent["weights"]) == set(child["weights"])
    differences = {k for k in parent["weights"] if not torch.equal(parent["weights"][k], child["weights"][k])}
    assert differences and all(k.startswith("reader.") for k in differences)
    assert child["tags"] == parent["tags"]
    assert child["options"] == parent["options"]
    assert child["vocab"] == parent["vocab"]
    assert child["symbols"] == parent["symbols"]
    assert child["report"]["auxiliary"]["exposure"] == digest(path(tag + "_exposure", ".json"))
