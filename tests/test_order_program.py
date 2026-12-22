"""Test the program algebra without reading any evaluation questions or labels."""

import ast
from random import Random

import pytest
import torch

from natlife.order_course import corpus, held, language
from natlife.order_fragments import fragments
from natlife.order_program import Relation, lower
from natlife.order_reader import Decoder, Reader, dataset, features, inventory, pack
from natlife.order_verify import inputs, reference


@pytest.mark.parametrize(
    "tokens",
    [
        ("pair", "spread", "ge", "ways"),
        ("chain", "rise", "below", "best"),
        ("span", "maximum", "all", "number"),
        ("schedule", "width", "negative", "best"),
        ("pair", "add", "all", "small", -1),
        ("span", "sum", "between", "number", 0, 3),
    ],
)
def test_reject(tokens):
    with pytest.raises(ValueError):
        Relation(*tokens)


def test_typed_formal_signatures():
    plans = list(language())
    assert len(set(plans)) == len(plans) > 1400
    assert {1, 2, 3} == {p.arity for p in plans}
    for p in plans:
        tree = ast.parse(lower(p))
        assert len(tree.body) == 1
        head = tree.body[0]
        assert head.name == "solve" and len(head.args.args) == p.arity
        assert isinstance(head.body[-1], ast.Return)
        assert not (
            {"eval", "exec", "open", "__import__", "compile"}
            & {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        )


def test_holdout_and_partial_labels():
    train, heldout = corpus()
    assert not set(q for q, p in train) & set(q for q, p in heldout)
    left = {p.tokens()[:4] for q, p in train}
    right = {p.tokens()[:4] for q, p in heldout}
    assert not left & right
    assert all(not held(p) for _, p in train)
    assert all(held(p) for _, p in heldout)
    for text, d in fragments():
        assert 1 <= len(d) <= 2 and text and not (set(d) - {"view", "measure", "where", "reduce"})


def test_sparse_masks_and_gradient():
    torch.manual_seed(1534)
    plans, labels, index = inventory()
    assert index.shape == (len(plans), 7)
    vocab, xs, y = dataset([("若干步", plans[2])], ["另一个问题"], labels, [("相邻", {"view": "span"})])
    assert (y[1, 1:] == -100).all()
    assert y[2, 0] == -100 and (y[2] != -100).sum() == 1
    net = Reader(len(vocab) + 1, labels)
    out = net(*pack(xs))
    assert len(out) == len(labels)
    loss = sum(torch.nn.functional.cross_entropy(z, t) for z, t in zip(out, y.T, strict=True))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    reader = Decoder(dict(vocabulary=vocab, state=net.state_dict(), labels=labels))
    assert features([""], vocab) == [[0]]
    assert all(v in plans and 0 <= s <= 1 and 0 <= c <= 1 for v, s, c in reader.read(["", "未曾出现"]))


def test_references_are_independent_of_emission():
    assert reference(Relation("span", "sum", "below", "gap_total"), [2, -4, 2], 0) == 5
    assert reference(Relation("chain", "unit", "negative", "ways"), [4, 2, 2]) == 2
    assert reference(Relation("schedule", "value", "positive", "ways"), [[0, 2, 4], [2, 3, 4]]) == 2
    assert reference(Relation("pair", "absolute", "inside", "number"), [2, 2, 2], 0, 1) == 0
    assert reference(Relation("span", "minimum", "all", "weighted"), [2, 3]) == 9
    assert min(len(list(inputs(p, Random(97), n=5))) for p in language()) == 5
