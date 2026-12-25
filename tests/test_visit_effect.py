import pytest

from natlife.native_probe import summarize
from natlife.visit_effect import group_effect


def record(**kwargs):
    row = dict(
        targets=["不清楚。", "甲"],
        written=["“不清楚”", "甲"],
        explicit=["不清楚。", "甲。"],
        blank="不清楚！",
        first=["甲", "甲"],
        last="甲",
        cleared="不清楚！",
        parity=[],
        margin=[3.0, -1.0],
        weight_delta=[0.1, 0.2],
    )
    return dict(row, **kwargs)


def test_literal_separate_and_ambiguous():
    effect = group_effect([record()])
    assert effect["literal_correct"] == 1 and effect["literal_both"] == 0
    assert effect["score"]["written_both"] == 1 and effect["score"]["blank"] == 1
    assert summarize([record(written=["不清楚原因。", "甲"])])["written"] == 1
    with pytest.raises(ValueError):
        summarize([record(targets=["甲。", "甲"])])
    with pytest.raises(ValueError):
        summarize([record(targets=["…", "。"])])


def test_margin_orientation():
    for margins in [[3.0, -1.0], [-1.0, 3.0]]:
        effect = group_effect([record(margin=margins)])
        assert effect["median_abs_bias"] == 2 and effect["median_signed_effect"] == 1
        assert effect["bias_exceeds_effect"] == 1
    effect = group_effect([record(margin=[-1.0, -3.0])])
    assert effect["median_abs_effect"] == 2 and effect["median_signed_effect"] == -2
    assert effect["effect_exceeds_bias"] == 1
    with pytest.raises(ValueError):
        group_effect([record(margin=[1.0, float("nan")])])
