import ast
import tokenize

import pytest
import torch

from natlife.induction_audit import family
from natlife.order_token_fit import corpus, inventory
from natlife.order_tokens import END, START, WINDOW, Emitter, NextToken, lexical, source


def test_lexical_roundtrip_and_window_do_not_include_targets():
    snippet = "def solve(x):\n    if x == 0:\n        return -1\n    return 1 / x\n"
    seq = lexical(snippet)
    assert ast.dump(ast.parse(snippet)) == ast.dump(ast.parse(source(seq)))
    with pytest.raises(ValueError):
        source(((tokenize.ENDMARKER, ""),))
    fields, alphabet, x, y, ids, plans = inventory({("example",): snippet})
    assert x.shape == (len(seq) + 1, WINDOW) and (x[0] == START).all()
    assert torch.equal(x[1:, -1], y[:-1]) and y[-1] == END
    assert not ids.any() and not plans.any() and fields == (("example",),)
    assert [alphabet[i - 2] for i in y[:-1].tolist()] == list(seq)


def test_held_lexical_families_do_not_cross_partition():
    train, dev = corpus()
    assert len(train) == 1101 and len(dev) == 427
    assert not set(train) & set(dev)
    assert {family(t) for t in train.values()}.isdisjoint({family(t) for t in dev.values()})


def test_emission_uses_only_own_lexical_tokens(monkeypatch):
    import natlife.order_program as order

    def forbidden(*args, **kwargs):
        raise AssertionError("compiler used in emission")

    monkeypatch.setattr(order, "lower", forbidden)
    fields = (("one", "two"),)
    net = NextToken(3, fields)
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
        net.decide[-1].bias[END] = 10
    model = Emitter(dict(fields=fields, model=net.state_dict(), alphabet=((tokenize.NAME, "x"),)))
    result = model.emit([("one",), ("two",)])
    assert all(r["eos"] and r["tokens"] == 0 and r["answer"] == "" for r in result)
    assert model.emit([]) == []
