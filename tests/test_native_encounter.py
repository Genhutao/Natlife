from natlife.native_encounter import KINDS, pair
from natlife.native_probe import summarize
from natlife.native_train import first


def test_native_pairs_change_support_and_target_only():
    for novel in (False, True):
        for i in range(len(KINDS) * 25):
            a, b = pair(i, novel=novel)
            assert a.events != b.events and a.question == b.question
            assert a.answer != b.answer and a.category == b.category
            assert a.answer not in a.question and b.answer not in a.question
    assert first([1, 2, 4, 0], [1, 2, 0]) == 2


def test_correct_pair_not_implied_by_a_different_response_or_margin():
    r = dict(
        targets=["甲", "乙"],
        written=["乙", "甲"],
        explicit=["甲", "乙。"],
        blank="甲",
        margin=[1, 2],
        weight_delta=[1, 1],
    )
    score = summarize([r])
    assert score["written_both"] == 0 and score["explicit_both"] == 1
    assert score["changed"] == score["margin_both"] == 1 and score["blank"] == 1
