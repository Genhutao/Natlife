from dataclasses import replace

import pytest
import torch

from natlife.claims_dynamics import Evidence
from natlife.native_signal import blend, capture, energy, gap, report, restore, slices
from natlife.place_bound_fit import mark
from natlife.place_evidence import OUTPUT
from natlife.place_runtime import project, unique
from natlife.place_view import View
from natlife.voice_continuity import extend
from natlife.voice_return import VoiceReturn
from natlife.wave_eval import cohorts, paired


def test_location_and_identity_follow_the_same_report():
    slots = {k: [] for k in OUTPUT}
    key = ("thing", "笔记本", "position")
    a = Evidence(key, "工具间", "report", 1, 3, chain=("琥珀", "晚风"))
    b = replace(a, turn=2, value="学校", chain=("老岳",))
    c = replace(a, turn=3, chain=("如竹", "镜湖"))
    repeated = replace(a, turn=4)
    slots["via"] = [a, b, c, repeated]
    q = View("nearest", "笔记本", location="工具间")
    style, refs, values, *_ = project(q, slots)
    assert style == "closest" and unique(refs) == (1, 3, 4) and values["K"] == "晚风、镜湖"
    assert project(replace(q, act="outer"), slots)[2]["K"] == "琥珀、如竹"
    assert project(replace(q, location="楼梯"), slots)[:2] == ("no_chain", ())
    assert project(replace(q, location="学校"), slots)[1] == (b,)
    # With no location pointer, the pre-existing last-chain semantics apply.
    assert project(replace(q, location=""), slots)[2]["K"] == "晚风"


def test_verification_does_not_cross_places():
    k = ("thing", "车票", "position")
    a = Evidence(k, "楼下", "verified", 4, 1, observer="柳月")
    b = replace(a, turn=5, observer="小茹", value="书桌")
    slots = {key: [] for key in OUTPUT}
    slots["witness"] = [a, b, replace(b, chain=("另一个人",), turn=6)]
    q = View("agent", "车票", location="楼下")
    assert project(q, slots)[1] == (a,)
    assert project(replace(q, location="车站"), slots)[:2] == ("not_named", ())


def test_inverted_mentions_retain_both_boundaries():
    ex = mark("nearest", "在哪间Y找到X的消息来自谁？", "画册", "木屋")
    assert ex.slots == (8, 9, 0, 0, 4, 5)
    assert ex.text[ex.slots[0] - 1 : ex.slots[1]] == "画册"
    assert ex.text[ex.slots[4] - 1 : ex.slots[5]] == "木屋"
    assert mark("truth", "X真的在Y吗", "画册", "木屋").slots[4:] == (0, 0)
    with pytest.raises(ValueError):
        mark("nearest", "X在Y还是X在这", "画册", "木屋")


def test_voice_growth_keeps_existing_token_numbers():
    with torch.random.fork_rng():
        torch.manual_seed(112)
        model = VoiceReturn([84, 6, 93, 13])

        class Stub:
            class encoder:
                tok_emb = torch.nn.Embedding(150, 64)

        bigger, order = extend(model, Stub, {0, 1, 2, 13, 100})
        assert order == [84, 6, 93, 13, 2, 100]
        assert torch.equal(model.words.weight, bigger.words.weight[:6])
        assert torch.equal(bigger.index[order], torch.arange(2, 8))


def test_blend_only_installs_read_weights_and_has_no_aliases():
    class Bank:
        def __init__(self, n):
            self.live_W1 = torch.full((3, 2), float(n))
            self.live_W2 = torch.zeros(2, 3)
            self.live_S1 = torch.tensor([27])

    m = [Bank(i) for i in range(8)]
    first = capture(m)
    for b in m:
        b.live_W1.add_(1)
    second = capture(m)
    parts = slices(8)
    assert sum(parts.values(), ()) == tuple(range(8))
    restore(m, blend(first, second, parts["middle"]))
    d = gap(first, capture(m))
    assert [i for i, v in enumerate(d) if v > 0] == list(parts["middle"])
    assert energy(d) == pytest.approx((6 * len(parts["middle"])) ** 0.5)
    assert all(b.live_S1.item() == 27 for b in m)
    restore(m, first)
    assert energy(gap(first, capture(m))) == 0
    with pytest.raises(ValueError):
        blend(first, second[:1], ())


def test_empty_difference_is_not_learning():
    row = dict(
        changed=[0],
        distances=[[0.0, 0.0], [0.0, 0.0]],
        margins=[-2.0, -2.0],
        trajectory=[[-1.0, -2.0], [-1.0, -2.0]],
        exact=1,
        delta=0.0,
        generation_changed=False,
        substitutions={"early": [-2.0, -2.0]},
    )
    out = report([row])
    assert out["median_fraction_after_suffix"] is None
    assert not out["complete_pairs"] and out["shared_bias_larger"] == 1 and not out["both_preferred"]


def test_paired_nll_rejects_changed_target_or_earlier_split():
    old = dict(
        uid="a", part="dev", cohort="prior", family="a", positions=12, lengths=[2, 4], nll=[4.0, 4.0]
    )
    fresh = dict(old, uid="b", cohort="new")
    assert cohorts([old, fresh], [old]) == {"a": "prior", "b": "new"}
    with pytest.raises(ValueError):
        cohorts([dict(old, part="train")], [old])
    with pytest.raises(ValueError):
        cohorts([dict(old, part="dev")], [dict(old, part="train")])
    with pytest.raises(ValueError):
        cohorts([old, old], [old])
    with pytest.raises(ValueError):
        paired([old], [dict(old, lengths=[1, 4])])
    result = paired([old], [dict(old, nll=[1.0, 2.0])], repeats=50)
    assert result["improved"] == 1 and result["mean"] == -1.0
