"""Course-only checks for the character reader and its one-shot integration."""

from random import Random

import pytest
import torch

from natlife import order_token_run, typed_actions_decode
from natlife.order_concepts import (
    AUX,
    ConceptReader,
    Decoder,
    canonical,
    encode,
    factors,
    inventory_with_factors,
    learn,
    targets,
    training_data,
)
from natlife.order_concepts_fit import CHECK_EXTRA, EXTRA, contrast, curriculum, statement
from natlife.order_concepts_run import check_disjoint, driver
from natlife.order_course import held, language
from natlife.order_program import AFFINE, Relation
from natlife.order_reader import SLOTS
from natlife.program_provenance import fingerprint


def test_indexed_operands_and_normalization():
    q = canonical("读数 records[i] ≤ 2 × records[j]")
    assert q == canonical("读数 x[p]<=2*x[q]")
    assert q != canonical("读数 x[q]<=2*x[p]")
    assert q != canonical("读数 x[p]<2*x[q]")
    assert q != canonical("读数 x[p]<=3*x[q]")
    assert "records" not in q


def test_auxiliary_targets_and_complete_inventory():
    domain, labels, matrix = inventory_with_factors()
    assert matrix.shape == (len(domain), len(SLOTS) + len(AUX) - 1)
    for p, row in zip(domain, matrix, strict=True):
        assert row.tolist() == encode(targets(p), labels)[1:]
    for key, (a, b) in AFFINE.items():
        assert factors(dict(measure=key)) == dict(measure=key, first=a, second=b)
    for interval, lo, hi in (
        ("left_closed", 1, -1),
        ("right_closed", -1, 1),
        ("inside", -1, -1),
        ("between", 1, 1),
        ("above", -1, 0),
        ("nonpositive", 0, 1),
        ("all", 0, 0),
    ):
        assert factors(dict(where=interval)) == dict(where=interval, lo_edge=lo, hi_edge=hi)


def test_label_masks_do_not_assign_false_negatives_to_local_clues():
    domain, labels, _ = inventory_with_factors()
    _, _, y = training_data(
        [("整句", domain[0])], ["范围外"], [("局部", {"measure": "backward3"})], labels,
    )
    assert (y[0] >= 0).all()
    assert y[1, 0] == 0 and (y[1, 1:] == -100).all()
    known = {name for name, target in zip((*SLOTS, *AUX), y[2], strict=True) if target != -100}
    assert known == {"measure", "first", "second"}


def test_padding_invariance_and_finite_gradients():
    torch.manual_seed(332)
    _, labels, _ = inventory_with_factors()
    net = ConceptReader(8, labels).eval()
    ids = torch.tensor([[2, 6, 1, 7]])
    padded = torch.tensor([[2, 6, 1, 7, 0, 0, 0, 0, 0], [3, 4, 5, 2, 3, 4, 5, 3, 6]])
    before, after = net(ids), net(padded)
    for left, right in zip(before, after, strict=True):
        torch.testing.assert_close(left[0], right[0], atol=2e-6, rtol=1e-5)
    sum(out.square().sum() for out in after).backward()
    assert all(w.grad is not None and torch.isfinite(w.grad).all() for w in net.parameters())
    assert not net.letters.weight.grad[0].any()


def test_training_and_decode_with_sparse_and_unknown_text():
    rng = Random(44)
    plans = [p for p in language() if not held(p)]
    tiny = [(statement(p, rng), p) for p in rng.sample(plans, 6)]
    model, stats = learn(tiny, ["别的任务"], [("片段", {"view": "span"})], epochs=1)
    assert stats["loss"] and stats["parameters"] > 1000
    reader = Decoder(model)
    outputs = list(reader.read(["", "🪁", tiny[0][0]]))
    assert len(outputs) == 3 and not list(reader.read([]))
    assert all(p in reader.domain and 0 <= s <= 1 and 0 <= prob <= 1 for p, s, prob in outputs)
    with pytest.raises(ValueError):
        Decoder(dict(model, labels=()))


def test_synthetic_contrasts_and_group_split():
    rng = Random(843)
    assert set(CHECK_EXTRA).isdisjoint(EXTRA)
    for transfer in (False, True):
        base = "任意背景。"
        yes, no = contrast(base, rng, transfer=transfer)
        assert yes.startswith(base) and no.startswith(base) and yes != no
        assert no.endswith(CHECK_EXTRA if transfer else EXTRA)
    train, rejected, dev, outside = curriculum([])
    assert {p for _, p in train} == {p for p in language() if not held(p)}
    assert {p for _, p in dev["contrast"]} == {p for p in language() if held(p)}
    assert rejected and len(outside) == len(dev["contrast"])
    assert all(q.endswith(CHECK_EXTRA) for q in outside)


def test_overlap_checks_catch_changed_identifier_spelling():
    class Program:
        @staticmethod
        def check(condition, message):
            if not condition:
                raise ValueError(message)

    groups = {"private": [("某序列values[i]与values[j]", 0)]}
    check_disjoint(Program, groups, [], [], {}, ["其他提问"])
    with pytest.raises(ValueError, match="repeated"):
        check_disjoint(Program, groups, [], ["某序列arr[p]与arr[q]"], {}, [])


def test_private_driver_keeps_the_exact_threshold_and_fallback(monkeypatch):
    prior = order_token_run.inputs
    private = driver()
    assert order_token_run.inputs is prior and private.inputs is not prior
    q = ["甲", "乙", "丙"]
    plan = Relation("span", "sum", "ge", "longest")

    class Reader:
        @staticmethod
        def read(questions):
            assert questions == q
            return [(plan, score, 0.9) for score in (0.49, 0.5, 0.2)]

    class Emitter:
        @staticmethod
        def emit(tokens):
            assert tokens == [plan.tokens()]
            return [dict(answer="lexical")]

    def fallback(model, questions):
        assert model == "backup" and questions == [q[0], q[2]]
        return [dict(question_sha256=fingerprint(text), answer="legacy") for text in questions]

    monkeypatch.setattr(typed_actions_decode, "generate", fallback)
    backup = dict(architecture=dict(selection="other"), model="backup")
    out = private.emit((Reader(), Emitter()), backup, q)
    assert [item["answer"] for item in out] == ["legacy", "lexical", "legacy"]
    assert [item["question_sha256"] for item in out] == [fingerprint(text) for text in q]
