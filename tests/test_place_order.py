"""Chronological report selection and attribution operate on separate axes."""

from dataclasses import replace
from random import Random

import torch

from natlife.claims_dynamics import Evidence
from natlife.place_evidence import OUTPUT
from natlife.place_order import OrderedLens, OrderedView
from natlife.place_order_fit import family, loss
from natlife.place_runtime import project
from natlife.place_view import Lens
from natlife.quantity_net import code


def test_first_is_relative_to_the_proposition_and_keeps_ties():
    a = Evidence(("thing", "时钟", "position"), "礼堂", "report", 1, 9, "", ("蓝蓝", "小车"))
    b = replace(a, turn=2, value="浴室", chain=("小光", "小柏"))
    c = replace(b, turn=3, chain=("梅子", "乐乐"))
    d = replace(b, chain=("小青", "阿远"))
    slots = {k: [] for k in OUTPUT}
    slots["via"] = [a, b, d, c]
    view = OrderedView("nearest", location="浴室", order="first")
    assert project(view, slots)[1:3] == ((b, d), dict(V="", W="", K="小柏、阿远", S=""))
    assert project(replace(view, act="outer"), slots)[2]["K"] == "小光、小青"
    assert project(replace(view, order="last"), slots)[1] == (c,)
    assert project(replace(view, order="all"), slots)[1] == (b, d, c)
    assert project(replace(view, location="影院"), slots)[0] == "no_chain"


def test_expansion_preserves_place_heads_before_training():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(128)
        model = Lens().eval()
        model.location_reader = True
        expanded = OrderedLens.extend(model).eval()
        data = code(["我把项链收好了。", "谁最先传来消息？"])
        a = model(*data)
        b = expanded(*data)
        for parent, new in zip(a, (*b[:3], b[-1]), strict=True):
            torch.testing.assert_close(new, parent, atol=1e-5, rtol=1e-5)
        loss(expanded, family(Random(6552))).backward()
        assert expanded.decide.weight.grad[-4:].abs().sum() > 0
        assert expanded.find.weight.grad.abs().sum() > 0
